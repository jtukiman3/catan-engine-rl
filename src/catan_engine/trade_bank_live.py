"""Live, public-information negotiators for the trade-bank Phase 5 rules."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from .seafarers import RESOURCE_NAMES
from .trade_bank_learn import PUBLIC_FEATURE_NAMES, build_feature_row, predict_ridge, select_features
from .trade_rules import (PointView, RuleContext, ValueAcceptor, ValueProposer, _w_value, norm, phase_of,
                          proposal_offer_pool, select_proposal_offers)
from .trade_theories import HandTracker, TheoryNegotiator
from .trader import Decision, TradeWrapper, TurnsToBuildNegotiator, _view, offer_key


DEFAULT_RIDGE_PATH = Path("work/trade-bank/l-ridge-public.json")
SCENARIO_MAPS = {"base": "base", "new-shores": "ns", "four-islands": "fi"}


@lru_cache(maxsize=None)
def _load_ridge(path: str) -> dict:
    payload = json.loads(Path(path).read_text())
    if payload.get("features") != PUBLIC_FEATURE_NAMES:
        raise ValueError(f"ridge feature mismatch in {path}")
    for key in ("mean", "scale", "coef"):
        payload[key] = np.asarray(payload[key], dtype=np.float64)
    if not (len(payload["mean"]) == len(payload["scale"]) == len(payload["coef"]) == len(PUBLIC_FEATURE_NAMES)):
        raise ValueError(f"invalid ridge dimensions in {path}")
    return payload


def load_ridge(path: str | Path | None = None) -> dict:
    """Load and validate one exported ridge model once per process and model path."""
    selected = str(path or os.environ.get("TRADE_BANK_RIDGE", DEFAULT_RIDGE_PATH))
    return _load_ridge(selected)


@dataclass(frozen=True)
class LiveCandidate:
    give: dict
    receive: dict
    to: str | int
    partner: int
    x: np.ndarray
    branch_id: str | None = None

    @property
    def key(self) -> tuple:
        base = offer_key(self.give, self.receive)
        return base if self.to == "all" else base + (self.to,)


class LiveRuleContext:
    """Offline RuleContext semantics rebuilt from a live observation and public tracker state."""

    def __init__(self, observation: dict, tracker: HandTracker | list[dict[str, float]],
                 nonknight_plays: int, seafarers: bool):
        hands = tracker.hands if isinstance(tracker, HandTracker) else tracker
        if hands is None:
            raise ValueError("the public hand tracker has not observed the game")
        self.observation = observation
        self.pv = PointView(observation, hands, nonknight_plays, seafarers)
        self.rule = RuleContext(self.pv)
        scenario = self.pv.view["scenario"]["id"]
        if scenario not in SCENARIO_MAPS:
            raise ValueError(f"trade-bank live rules have no map feature for scenario {scenario!r}")
        self.map_name = SCENARIO_MAPS[scenario]
        self.phase = phase_of(self.pv)

    def feature_row(self, give: dict, receive: dict, partner: int, to: str | int,
                    feature: dict | None = None) -> np.ndarray:
        feature = feature or self.rule.features(give, receive, partner)
        row = build_feature_row(
            self.rule, kind="propose", map_name=self.map_name, phase=self.phase, give=give,
            receive=receive, trade_partner=partner,
            attributed_partner=None if to == "all" else partner, feature=feature,
            offer_to_all=to == "all")
        # build_design stores its matrix as float32; use the same representation so snapshot parity is exact.
        return np.asarray(select_features(np.asarray(row), "public"), dtype=np.float32)

    def candidates(self) -> list[LiveCandidate]:
        """Publicly plausible (offer, route) alternatives in the bank's shared offer universe."""
        out = []
        pool = proposal_offer_pool(self.pv)
        plausible_for = lambda give, receive: [seat for seat in self.pv.opponents()
                                                if self.pv.plausible(seat, receive, give)]
        offers, _ = select_proposal_offers(self.rule, pool, lambda give, receive: bool(plausible_for(give, receive)))
        for give, receive in offers:
            plausible = plausible_for(give, receive)
            if not plausible:
                continue
            routes: list[str | int] = ["all", *plausible]
            for to in routes:
                partner = plausible[0] if to == "all" else int(to)
                out.append(LiveCandidate(dict(give), dict(receive), to, partner,
                                         self.feature_row(give, receive, partner, to)))
        return out

    def point_candidates(self, point: dict) -> list[LiveCandidate]:
        """Rebuild the labelled alternatives of a stored bank point (used by the parity audit)."""
        branches = {branch["id"]: branch for branch in point["branches"]}
        out, seen = [], set()
        for offer in point["offers"]:
            route_ids = [bid for bid in offer["routes"].values() if bid not in (None, "none", "unlabelled")]
            for bid in route_ids:
                if bid in seen:
                    continue
                seen.add(bid)
                if bid in (None, "none", "unlabelled"):
                    continue
                branch = branches[bid]
                partner = branch["partner"]
                to = "all" if offer["routes"].get("all") == bid else partner
                out.append(LiveCandidate(
                    dict(offer["give"]), dict(offer["receive"]),
                    to, partner,
                    self.feature_row(offer["give"], offer["receive"], partner,
                                     to, branch["features"]), bid))
        return out

    @staticmethod
    def point_offers(point: dict) -> list[tuple[tuple, tuple]]:
        """Canonical offer list stored by extraction, including offers whose outcomes hit the branch cap."""
        return [offer_key(offer["give"], offer["receive"]) for offer in point["offers"]]


class RidgeNegotiator(TheoryNegotiator):
    """Argmax public L-ridge proposer with the unchanged TTB acceptor."""

    def __init__(self, *, model_path: str | Path | None = None, **kwargs):
        self.model_path = model_path
        # relative=0 activates the public HandTracker; propose/respond below supply the Phase 5 rules.
        super().__init__(relative=0.0, **kwargs)

    @property
    def model(self) -> dict:
        return load_ridge(self.model_path)

    def live_context(self, observation: dict) -> LiveRuleContext:
        return LiveRuleContext(observation, self.tracker, self.nonknight_plays, self.seafarers)

    def choose(self, candidates: Iterable[LiveCandidate], exclude=()) -> LiveCandidate | None:
        excluded = set(exclude)
        available = [candidate for candidate in candidates if candidate.key not in excluded]
        if not available:
            return None
        prediction = predict_ridge(self.model, np.stack([candidate.x for candidate in available]))
        best, value = None, 0.0
        for candidate, estimate in zip(available, prediction):
            if estimate > value:
                best, value = candidate, float(estimate)
        return best

    def propose(self, observation: dict, exclude=()) -> dict | None:
        best = self.choose(self.live_context(observation).candidates(), exclude)
        if best is None:
            return None
        offer = {"give": dict(best.give), "receive": dict(best.receive)}
        if best.to != "all":
            offer["to"] = best.to
        return offer

    def respond(self, observation: dict) -> Decision:
        return TurnsToBuildNegotiator.respond(self, observation)


class WRuleNegotiator(TheoryNegotiator):
    """Live ValueProposer(W) and ValueAcceptor(W) through the shared public RuleContext."""

    def __init__(self, **kwargs):
        super().__init__(relative=0.0, **kwargs)
        self.proposer = ValueProposer("W", _w_value, require_own_gain=False)
        self.acceptor = ValueAcceptor("W", lambda ctx, give, get, partner: ctx.race_delta(give, get, partner))

    def live_context(self, observation: dict) -> LiveRuleContext:
        return LiveRuleContext(observation, self.tracker, self.nonknight_plays, self.seafarers)

    def propose(self, observation: dict, exclude=()) -> dict | None:
        live = self.live_context(observation)
        choice = self.proposer.choose(live.rule, proposal_offer_pool(live.pv), exclude)
        if choice is None:
            return None
        give, receive, to = choice
        offer = {"give": dict(give), "receive": dict(receive)}
        if to != "all":
            offer["to"] = to
        return offer

    def respond(self, observation: dict) -> Decision:
        view = _view(observation)
        trade = view.get("pending_trade")
        me = view["you"]["id"]
        if not trade or trade["from"] == me:
            return Decision(False, "no offer to answer")
        if trade["to"] != "all" and trade["to"] != me:
            return Decision(False, "offer addressed to another seat")
        if any(n and resource not in RESOURCE_NAMES for side in (trade["receive"], trade["give"])
               for resource, n in side.items()):
            return Decision(False, "non-resource cards")
        give, get = norm(trade["receive"]), norm(trade["give"])
        accepted = self.acceptor.accept(self.live_context(observation).rule, give, get, trade["from"])
        return Decision(accepted, "positive W" if accepted else "non-positive W")


def _factory(seed: int, *, family: str, negotiator):
    if family == "base":
        from .builder import builder_factory
        return TradeWrapper(builder_factory(seed), negotiator())
    from .expansion_builder import seafarers_explore
    return TradeWrapper(seafarers_explore(seed), negotiator(seafarers=True))


def base_lridge(seed: int) -> TradeWrapper:
    return _factory(seed, family="base", negotiator=RidgeNegotiator)


def sea_lridge(seed: int) -> TradeWrapper:
    return _factory(seed, family="sea", negotiator=RidgeNegotiator)


def base_wrule(seed: int) -> TradeWrapper:
    return _factory(seed, family="base", negotiator=WRuleNegotiator)


def sea_wrule(seed: int) -> TradeWrapper:
    return _factory(seed, family="sea", negotiator=WRuleNegotiator)


__all__ = ["LiveRuleContext", "RidgeNegotiator", "WRuleNegotiator", "load_ridge",
           "base_lridge", "sea_lridge", "base_wrule", "sea_wrule"]
