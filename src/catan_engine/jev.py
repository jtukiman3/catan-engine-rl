"""TypeSafe Jev policy, separate from the rules and local RL policies.

Contract: https://docs.typesafe.ai/api (checked 2026-10-01).
Only the supplied private observation is accessible here. HTTP is opt-in by
constructing HttpTransport; one-choice decisions require no paid request.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
import os
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from .engine import IllegalAction
from .seafarers import COMMODITY_NAMES, RESOURCE_NAMES

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
MAX_OPTIONS = 255


class JevError(RuntimeError):
    """An unavailable or invalid external decision; never silently substituted."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise JevError("Jev HTTP redirect refused")


class HttpTransport:
    """Bounded official-host transport with no automatic charged retries.

    The request cap includes failures. Recreate explicitly to extend the cap.
    Credentials are never included in exception messages or decision records.
    """

    def __init__(self, api_key: str | None = None, *, max_requests: int = 100,
                 timeout: float = 20.0):
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self._key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        if not self._key:
            raise JevError("set TYPESAFE_API_KEY or pass an API key")
        self.max_requests, self.timeout, self.requests = max_requests, timeout, 0
        self._opener = urllib.request.build_opener(_NoRedirect())

    def __call__(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.requests >= self.max_requests:
            raise JevError("Jev request budget exhausted")
        data = json.dumps(body, allow_nan=False).encode()
        # Conservative local byte limit, not a provider token-count estimate.
        if len(data) > 100_000:
            raise JevError("Jev request exceeds local 100 KB input limit")
        request = urllib.request.Request(ENDPOINT, data=data, method="POST", headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        self.requests += 1
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                payload = json.loads(response.read(1_000_001))
        except urllib.error.HTTPError as error:
            raise JevError(f"Jev HTTP {error.code}; request was not retried") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            raise JevError("Jev connection or response failed; request was not retried") from None
        if not isinstance(payload, dict):
            raise JevError("Jev response must be an object")
        return payload


def decision_state(observation: dict[str, Any]) -> dict[str, Any]:
    """Retain public topology and own hand; omit UI coordinates/names/log prose."""
    view = observation["view"]
    state = {key: deepcopy(view[key]) for key in (
        "scenario", "phase", "current_player", "turn", "robber_hex", "pirate_hex",
        "options", "turn_order", "acting_players", "paired_turn", "special_build", "supply",
        "bank", "buildings", "routes", "you", "pending_trade", "expansions",
        "commodity_bank", "knights", "walls", "barbarian", "event_die", "last_roll",
        "metropolis_tracks", "merchant", "progress_decks", "progress_choice", "turn_flags",
        "visible_events", "history_start_step", "visibility_version") if key in view}
    state["players"] = [{key: deepcopy(player[key]) for key in (
        "id", "public_hand_count", "development_count", "played_knights", "score",
        "visible_score", "has_longest_route", "has_largest_army", "progress_count",
        "progress_vp", "improvements", "defender_points", "walls", "has_merchant") if key in player}
        for player in view["players"]]
    state["hexes"] = {hid: {key: deepcopy(h[key]) for key in (
        "terrain", "number", "vertices", "fog") if key in h}
        for hid, h in view["layout"]["hexes"].items()}
    state["edges"] = deepcopy(view["layout"]["edges"])
    state["ports"] = deepcopy(view["layout"].get("ports", []))
    return state


def describe_action(action: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    """Attach exact local facts so the model needn't decode coordinate IDs."""
    view = observation["view"]
    vertices = {action["vertex"]} if "vertex" in action else set()
    edge_id = action.get("to_edge", action.get("edge"))
    if edge_id:
        edge = view["layout"]["edges"][edge_id]
        vertices.update((edge["a"], edge["b"]))
    adjacent = []
    for hid, hex_ in view["layout"]["hexes"].items():
        if not vertices.intersection(hex_["vertices"]):
            continue
        number = hex_.get("number")
        adjacent.append({"terrain": hex_["terrain"], "number": number,
                         "production_chances_out_of_36": 6 - abs(7 - number) if number else 0,
                         "robber_blocks": hid == view.get("robber_hex")})
    result = {"action": deepcopy(action)}
    if adjacent:
        result["adjacent_hexes"] = adjacent
    return result


class JevPolicy:
    """Choose templates and dependent card quantities using typed Choices.

    More than 255 options use a hierarchy of groups without dropping options.
    This changes the decision procedure and is recorded in ``decisions``.
    Each request records provider confidence separately from option probability.
    A low-confidence hybrid can use these records; no fallback is hidden here.
    """

    def __init__(self, transport: Callable[[dict[str, Any]], dict[str, Any]], *,
                 model: str = MODEL, state_format: str = "structured", max_requests: int = 100,
                 event_sink: Callable[[dict[str, Any]], None] | None = None):
        if state_format not in {"structured", "compact_json"}:
            raise ValueError("state_format must be structured or compact_json")
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        self.transport, self.model, self.state_format = transport, model, state_format
        self.max_requests, self.request_count = max_requests, 0
        self.decisions: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self.recent_actions: list[dict[str, Any]] = []
        self.event_sink = event_sink

    def _record(self, event: str, **fields: Any) -> None:
        if self.event_sink is not None:
            self.event_sink({"event": event, "request": self.request_count, **deepcopy(fields)})

    def _choose(self, state: dict[str, Any], options: list[Any], instruction: str) -> int:
        if not options:
            raise IllegalAction("Jev received no executable choices")
        if len(options) == 1:
            return 0
        if len(options) > MAX_OPTIONS:
            groups = [options[i:i + MAX_OPTIONS] for i in range(0, len(options), MAX_OPTIONS)]
            group = self._choose(state, groups, "Choose the group containing the best option. " + instruction)
            return group * MAX_OPTIONS + self._choose(state, groups[group], instruction)
        # Choice criteria accept text, objects, or lists, not bare numbers.
        # Keep numeric quantities explicit inside an object (live API 422).
        criteria = {f"option_{i}": option if isinstance(option, (str, dict, list)) else {"value": option}
                    for i, option in enumerate(options)}
        body = {"model": self.model,
                "state": state if self.state_format == "structured" else json.dumps(state, separators=(",", ":")),
                "questions": {"action": {"type": "choice", "instructions": instruction,
                                           "criteria": criteria}}}
        if self.request_count >= self.max_requests:
            raise JevError("Jev policy request budget exhausted")
        self.request_count += 1
        self._record("jev_request", body=body, state_format=self.state_format)
        started = time.monotonic()
        try:
            response = self.transport(body)
        except Exception as exc:
            self.failures.append({"request": self.request_count, "error_type": type(exc).__name__,
                                  "elapsed_seconds": time.monotonic() - started})
            self._record("jev_failure", failure=self.failures[-1])
            raise
        self._record("jev_response", response=response, elapsed_seconds=time.monotonic() - started)
        problem = "answer schema"
        try:
            answer = response["answers"]["action"]
            if not isinstance(answer, dict):
                raise ValueError
            choice = answer["choice"]
            probabilities = answer["probabilities"]
            confidence = answer["confidence"]
            if not isinstance(probabilities, dict):
                raise ValueError
            if answer["type"] != "choice" or choice not in criteria:
                raise ValueError
            if set(probabilities) != set(criteria):
                problem = "option keys do not match"
                raise ValueError
            values = list(probabilities.values())
            if any(type(value) not in (float, int) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in values + [confidence]):
                problem = "probabilities or confidence out of range"
                raise ValueError
            if not math.isclose(sum(values), 1.0, abs_tol=0.02):
                problem = f"probabilities sum to {sum(values):.8g}"
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.failures.append({"request": self.request_count, "problem": problem,
                                  "response": deepcopy(response),
                                  "elapsed_seconds": time.monotonic() - started})
            self._record("jev_failure", failure=self.failures[-1])
            raise JevError(f"Jev returned an invalid choice distribution: {problem}") from None
        self.decisions.append({"model": response.get("model"), "choice": choice,
                               "confidence": confidence, "probabilities": deepcopy(probabilities),
                               "usage": deepcopy(response.get("usage", {})),
                               "elapsed_seconds": time.monotonic() - started,
                               "options": deepcopy(criteria), "state_format": self.state_format,
                               # Live responses sometimes disagree with the docs'
                               # argmax claim by 0.01. Preserve the model's named
                               # legal decision and expose the inconsistency.
                               "warnings": (["provider_choice_not_argmax"]
                                            if probabilities[choice] < max(values) else [])})
        self._record("jev_choice", choice=choice, warnings=self.decisions[-1]["warnings"])
        return list(criteria).index(choice)

    def _cards(self, state: dict[str, Any], capacity: dict[str, int], count: int,
               instruction: str) -> dict[str, int]:
        remaining = dict(capacity)
        selected: dict[str, int] = {}
        if count < 0 or count > sum(remaining.values()):
            raise IllegalAction("card choice exceeds available supply")
        while count:
            resources = [r for r in remaining if remaining.get(r, 0)]
            context = {**state, "cards_already_selected": selected, "cards_remaining_to_choose": count}
            resource = resources[self._choose(context, resources, instruction + " Choose a resource type.")]
            other_capacity = sum(remaining.values()) - remaining[resource]
            amounts = list(range(max(1, count - other_capacity), min(count, remaining[resource]) + 1))
            amount = amounts[self._choose(context, amounts, instruction + f" How many {resource} cards?")]
            selected[resource] = amount
            remaining[resource] = 0
            count -= amount
        return selected

    def _trade_bundle(self, state: dict[str, Any], capacity: dict[str, int], instruction: str) -> dict[str, int]:
        remaining = dict(capacity)
        selected: dict[str, int] = {}
        while any(remaining.values()):
            resources = [r for r in remaining if remaining.get(r, 0)]
            if selected:
                resources.append("FINISH_BUNDLE")
            context = {**state, "bundle_so_far": selected}
            resource = resources[self._choose(context, resources, instruction)]
            if resource == "FINISH_BUNDLE":
                break
            amounts = list(range(1, remaining[resource] + 1))
            selected[resource] = amounts[self._choose(context, amounts, f"How many {resource} cards in this trade bundle?")]
            remaining[resource] = 0
        return selected

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        if observation.get("terminated") or observation.get("truncated"):
            raise IllegalAction("episode has ended")
        ck = "cities_knights" in view.get("expansions", [])
        hand = {**view["you"]["resources"], **(view["you"].get("commodities", {}) if ck else {})}
        materials = RESOURCE_NAMES + (COMMODITY_NAMES if ck else ())
        actions = [action for action in observation["action_templates"]
                   if action["type"] != "propose_trade" or sum(hand.values())]
        state = decision_state(observation)
        state["recent_own_actions"] = deepcopy(self.recent_actions[-12:])
        index = self._choose(state, [describe_action(a, observation) for a in actions],
                             "Choose the available CATAN action that best improves your chance to reach the target score first. "
                             "Your seat and hand are in you. Other hands and unrevealed terrain are unknown. "
                             "All listed action templates are legal. Avoid repeating a trade offer that did not improve your hand; "
                             "end the turn when no useful action remains. Production frequencies and legality are computed by code. "
                             "Visible events retain publicly known resource changes; missing identities are unknown. "
                             "In Cities & Knights consider barbarian timing, active knight strength, city improvements and "
                             "metropolises. Commodities are CLOTH, PAPER and COIN. Progress choices can reveal a hand "
                             "to you by card rules; those revelations are in progress_choice.")
        action = deepcopy(actions[index])
        if action["type"] in {"discard", "choose_gold"}:
            discard = action["type"] == "discard"
            cards = self._cards(state, hand if discard else view["bank"], action["count"],
                                "Choose cards to discard while preserving useful builds." if discard
                                else "Choose gold resources that improve useful builds.")
            action["resources"] = cards if discard else list(Counter(cards).elements())
        elif action["type"] == "progress_choice" and "count" in action:
            action["cards"] = self._cards(state, view["progress_choice"]["cards"], action["count"],
                "Choose the required cards for this progress-card effect; preserve your useful builds or take useful cards.")
        elif action["type"] == "propose_trade":
            # Reserve one resource type for the requested side, so bundles can
            # always be nonempty and disjoint even when the hand spans all five.
            resource = materials[self._choose(state, list(materials),
                "Which resource should this trade request? The offered bundle will exclude it.")]
            give_capacity = {r: count if r != resource else 0 for r, count in hand.items()}
            if not sum(give_capacity.values()):
                alternatives = [r for r in materials if r != resource]
                resource = alternatives[self._choose(state, alternatives,
                    "Choose a requested resource different from the only type in your hand.")]
                give_capacity = {r: count if r != resource else 0 for r, count in hand.items()}
            give = self._trade_bundle(state, give_capacity, "Choose resources to offer, or finish the nonempty offer.")
            receive_capacity = {r: (19 if r in RESOURCE_NAMES else 12) if r not in give else 0 for r in materials}
            # The designated requested type must appear in the received bundle.
            quantities = list(range(1, receive_capacity[resource] + 1))
            count = quantities[self._choose({**state, "give": give}, quantities,
                                f"How many {resource} cards should the partner give? They may reject.")]
            receive_capacity[resource] = 0
            receive = {resource: count}
            extra = ["FINISH_BUNDLE", "ADD_ANOTHER_RESOURCE"]
            if any(receive_capacity.values()) and self._choose({**state, "give": give, "receive": receive}, extra,
                    "Finish the requested bundle or request additional resource types?"):
                receive.update(self._trade_bundle({**state, "give": give, "receive": receive}, receive_capacity,
                              "Choose additional resources to request from the partner, or finish."))
            action.update(give=give, receive=receive)
        self.recent_actions.append({"turn": view["turn"], "action": deepcopy(action)})
        self.recent_actions = self.recent_actions[-12:]
        return action
