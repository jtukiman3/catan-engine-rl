#!/usr/bin/env python3
"""Offline checks of the JEV brief with fake transports only (no paid requests).

1 size: (A) current JevPolicy, (B) raw decision_state + brief options,
  (C) brief state + brief options, on naturally visited 3-seat Builder
  positions on fresh layouts.
2 hidden-information invariance on Python-engine games (hidden swaps).
3 distinguishability of option annotations.
4 sufficiency: Builder's value weights applied to brief annotations only.
5-6 macros and full games: BriefJevPolicy with a deterministic fake against
  two Builders, seat-rotated, fresh layouts.

  PYTHONPATH=src python scripts/check_jev_brief.py --output work/jev-brief-20261005/brief/offline
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import experiment_jev_brief as X  # noqa: E402
from catan_engine.builder import BuildPolicy  # noqa: E402
from catan_engine.builder_features import Position  # noqa: E402
from catan_engine.jev import JevPolicy  # noqa: E402
from catan_engine.jev_brief import BriefJevPolicy, PublicPlays, brief_choices, brief_options, brief_state  # noqa: E402
from catan_engine.model import Resource  # noqa: E402
from catan_engine.rl import SeafarersEnv  # noqa: E402
from catan_engine.seafarers import SeafarersGame  # noqa: E402

CHECK_BOARD_START, GAME_CHECK_START, INVARIANCE_START = 720_000_000, 720_100_000, 720_200_000
IDS = re.compile(r"\b(v\d+|e\d+|h_q\d+_r\d+)\b")


def first_choice(body):
    criteria = body["questions"]["action"]["criteria"]
    key = next(iter(criteria))
    return {"answers": {"action": {"type": "choice", "choice": key, "confidence": 1.0,
                                   "probabilities": {k: float(k == key) for k in criteria}}}}


def captured_body(policy_factory, obs, known, recent):
    bodies = []

    def transport(body):
        bodies.append(body)
        return first_choice(body)
    policy = policy_factory(transport)
    policy.recent_actions = deepcopy(recent)
    if isinstance(policy, BriefJevPolicy):
        policy.memory.counts.update(known)
        policy.memory.last_step = max([e["step"] for e in obs["view"].get("visible_events", [])], default=-1)
    policy.choose_action(obs)
    return bodies[0] if bodies else None


def quantiles(values):
    values = sorted(values)
    return {"n": len(values), "median": statistics.median(values), "p95": values[int(0.95 * (len(values) - 1))],
            "mean": round(statistics.mean(values), 1), "max": values[-1]}


# ------------------------------------------------------------ 1, 3, 4: positions

BUILDER_WEIGHTS = {"vp": 20, "income_total": 8, "income_variety": 2, "expansion_quality": .08,
                   "route_length": .3, "knights": .7, "development_cards": .6, "hand_size": .1,
                   "discard_risk": -.25, "afford_city": -.25, "afford_settlement": -.35}  # builder.BuildPolicy.value


def brief_value(state: dict, effects: dict) -> float:
    """Builder's value weights applied to brief state and option effects only."""
    w = BUILDER_WEIGHTS
    vp = state["vp_incl_hidden"] + effects.get("vp_change", 0)
    if vp >= state["vp_target"]:
        return 10000.0
    change = effects.get("income_change_per_roll", {})
    income = {r: v + change.get(r, 0) for r, v in state["income_cards_per_roll"].items()}
    sites = effects.get("open_sites_top3_after", state["open_sites_top3"])
    quality = sum(site["pips"] / (site["roads"] + 1) for site in sites)
    hand = sum(effects["hand_after"].values()) if "hand_after" in effects else state["hand_cards"]
    lost = state["cards_lost_if_seven_now"] + effects.get("cards_lost_if_seven_change", 0)
    rounds = {**state["rounds_to_afford"], **effects.get("rounds_to_afford_after", {})}
    dead = effects.get("cannot_build_after", state["cannot_build"])
    return (w["vp"] * vp + w["income_total"] * sum(income.values())
            + w["income_variety"] * sum(v > 1e-9 for v in income.values())
            + w["expansion_quality"] * quality
            + w["route_length"] * min(effects.get("road_length_after", state["longest_road"]["length"]), 4)
            + w["knights"] * min(effects.get("knights_after", state["largest_army"]["knights"]), 3)
            + w["development_cards"] * effects.get("dev_cards_held_after", sum(state["dev_cards_held"].values()))
            + w["hand_size"] * hand + w["discard_risk"] * lost / 6
            + w["afford_city"] * (rounds["city"] or 0) * ("city" not in dead)
            + w["afford_settlement"] * (rounds["settlement"] or 0) * ("settlement" not in dead))


WAIT = ("End turn", "Roll dice", "Finish road building")


def brief_scorer(body: dict) -> int:
    """Argmax of Builder's value weights; ties prefer waiting, then the first option."""
    state = body["state"]
    options = list(body["questions"]["action"]["criteria"].values())
    ranked = [(round(brief_value(state, o["effects"]), 9), o["label"].startswith(WAIT), -i)
              for i, o in enumerate(options)]
    return -max(ranked)[2]


def procedure_scorer(body: dict) -> int:
    """Builder's tactical rules re-expressed over brief fields, then the value scorer.

    Robber: 3 x own income minus rivals' income; steal: most visible VP, then
    cards; Knight first when the army is not yours or the robber blocks you.
    """
    state = body["state"]
    options = list(body["questions"]["action"]["criteria"].values())
    labels = [o["label"] for o in options]
    for i, o in enumerate(options):
        if o["label"].startswith(("Build", "Play")) and brief_value(state, o["effects"]) >= 10000:
            return i
    if all(label.startswith("Move robber") for label in labels):
        own = state["income_total_cards_per_roll"]
        rivals = sum(o["income_total_cards_per_roll"] for o in state["opponents"])

        def block(o):
            e = o["effects"]
            return (3 * (own + sum(e.get("income_change_per_roll", {}).values()))
                    - (rivals + sum(e.get("opponent_income_change_per_roll", {}).values())))
        return max(range(len(options)), key=lambda i: (round(block(options[i]), 9), -i))
    if all(label.startswith("Steal") for label in labels):
        rivals = {o["seat"]: o for o in state["opponents"]}
        seat = lambda label: int(re.search(r"seat (\d+)", label).group(1))
        return max(range(len(options)), key=lambda i: (rivals[seat(labels[i])]["visible_vp"],
                                                       rivals[seat(labels[i])]["hand_cards"], -i))
    knight = next((i for i, label in enumerate(labels) if label.startswith("Play Knight")), None)
    if knight is not None and state["phase"] in ("roll", "action") and (
            state["largest_army"]["holder"] != state["seat"] or state["robber_cost_cards_per_roll"] > 0):
        return knight
    return brief_scorer(body)


NEAR_TIE = 0.05  # Builder value units; 1 VP = 20


def builder_gap(obs: dict, known: Counter, chosen: dict, pick: dict) -> float | None:
    """Builder's own value of its choice minus the brief pick (checker-only, never in a brief)."""
    if chosen["type"] in ("move_token", "steal", "discard") or pick["type"] in ("move_token", "steal", "discard"):
        return None
    policy = BuildPolicy(0)
    policy.used_nonknights = Counter(known)
    p = Position.from_observation({**obs, "known_development_plays": Counter(known)})

    def value(action):
        if action["type"] == "buy_development":
            return policy._purchase_value(p)
        after = p.after(action)
        return policy._road_building_value(after) if action.get("card") == "ROAD_BUILDING" else policy.value(after)
    return value(chosen) - value(pick)


def sufficiency(agree: Counter, per_type: dict, misses: Counter) -> dict:
    decided = agree[True] + agree[False]
    return {"agree": agree[True], "agreement_pct": round(100 * agree[True] / decided, 1) if decided else None,
            "by_builder_action": {k: {"n": v[True] + v[False], "agree": v[True],
                                      "pct": round(100 * v[True] / (v[True] + v[False]), 1)}
                                  for k, v in sorted(per_type.items())},
            "disagreements": dict(misses.most_common())}


def collect_positions(boards: list[dict]) -> tuple[list[dict], list[dict]]:
    positions, games = [], []
    for layout in boards:
        def visit(obs, seat, known, recent, action, continuing, plan):
            if len(obs["action_templates"]) >= 2:
                positions.append({"board": layout["board"], "seat": seat, "obs": deepcopy(obs), "known": known,
                                  "recent": deepcopy(recent), "builder_action": deepcopy(action),
                                  "builder_sequence": [deepcopy(action)] + plan,
                                  "builder_continuing": continuing})
            return False
        games.append(X.run_builder_game(layout["board"], visit))
    return positions, games


def measure_positions(positions: list[dict]) -> dict:
    sizes = defaultdict(list)
    by_phase = defaultdict(lambda: defaultdict(list))
    same_effects, same_stripped, same_entry = Counter(), Counter(), 0
    positions_with_same_effects = 0
    agree, agree_procedure = Counter(), Counter()
    disagreements, disagreements_procedure = Counter(), Counter()
    per_type, per_type_procedure = defaultdict(Counter), defaultdict(Counter)
    seconds = []
    sample = None
    for row in positions:
        obs, known, recent = row["obs"], row["known"], row["recent"]
        started = time.perf_counter()
        c = captured_body(lambda t: BriefJevPolicy(t), obs, known, recent)
        seconds.append(time.perf_counter() - started)
        a = captured_body(lambda t: JevPolicy(t), obs, known, recent)
        b = captured_body(lambda t: BriefJevPolicy(t, state_mode="raw"), obs, known, recent)
        phase = obs["view"]["phase"]
        for name, body in (("A", a), ("B", b), ("C", c)):
            sizes[name].append(X.body_bytes(body))
            by_phase[phase][name].append(X.body_bytes(body))
        sizes["C_state"].append(len(json.dumps(c["state"]).encode()))
        choices = brief_choices(obs, known)
        # 3 distinguishability: pairs of distinct actions with identical annotations.
        effects = defaultdict(list)
        stripped = defaultdict(list)
        entries = Counter(json.dumps(ch.entry, sort_keys=True) for ch in choices)
        same_entry += sum(n * (n - 1) // 2 for n in entries.values())
        for ch in choices:
            kind = "macro:" + ch.steps[-1]["type"] if len(ch.steps) > 1 else ch.steps[0]["type"]
            effects[json.dumps(ch.entry["effects"], sort_keys=True)].append(kind)
            stripped[json.dumps([IDS.sub("#", ch.entry["label"]), ch.entry["effects"]], sort_keys=True)].append(kind)
        found = False
        for groups, counter in ((effects, same_effects), (stripped, same_stripped)):
            for kinds in groups.values():
                for i in range(len(kinds)):
                    for j in range(i + 1, len(kinds)):
                        counter[" / ".join(sorted((kinds[i], kinds[j])))] += 1
                        found = found or groups is effects
        positions_with_same_effects += found
        # 4 sufficiency against Builder's own (non-continuation) choice.
        if not row["builder_continuing"]:
            kind = row["builder_action"]["type"] + (f":{row['builder_action']['card'].lower()}"
                                                    if "card" in row["builder_action"] else "")
            for scorer, tally, types, misses in ((brief_scorer, agree, per_type, disagreements),
                                                 (procedure_scorer, agree_procedure, per_type_procedure,
                                                  disagreements_procedure)):
                steps = choices[scorer(c)].steps
                pick, sequence = steps[0], row["builder_sequence"]
                # A trade sequence must match in full (same trades and final
                # build); other plans (Year of Plenty, then a build) are re-asked
                # by the brief policy, so their first step is the comparison.
                if len(steps) > 1 or (len(sequence) > 1 and sequence[0]["type"] == "maritime_trade"):
                    hit = steps == sequence
                else:
                    hit = pick == row["builder_action"]
                tally[hit] += 1
                types[kind][hit] += 1
                if not hit:
                    gap = builder_gap(obs, known, row["builder_action"], pick)
                    reason = ("tactical rule" if gap is None else
                              "near tie (<0.05)" if abs(gap) < NEAR_TIE else "value gap")
                    misses[f"builder {kind} / brief {pick['type']} [{reason}]"] += 1
        else:
            agree["continuation"] += 1
        if (sample is None and phase == "action" and obs["view"]["turn"] > 20 and len(choices) >= 6
                and any(len(ch.steps) > 1 for ch in choices)):
            sample = {"board": row["board"], "seat": row["seat"], "step": obs["step"], "state": c["state"],
                      "options": list(c["questions"]["action"]["criteria"].values()),
                      "instructions": c["questions"]["action"]["instructions"]}
    decided = agree[True] + agree[False]
    return {
        "positions": len(positions),
        "sizes_bytes": {k: quantiles(v) for k, v in sizes.items()},
        "sizes_by_phase_median_bytes": {p: {k: statistics.median(v) for k, v in d.items()} | {"n": len(d["A"])}
                                        for p, d in sorted(by_phase.items())},
        "brief_seconds": quantiles([round(s, 4) for s in seconds]),
        "distinguishability": {
            "identical_full_entries_pairs": same_entry,
            "identical_effects_pairs": sum(same_effects.values()),
            "identical_effects_by_type": dict(same_effects.most_common()),
            "positions_with_identical_effects": positions_with_same_effects,
            "identical_effects_and_label_without_ids_pairs": sum(same_stripped.values()),
            "identical_effects_and_label_without_ids_by_type": dict(same_stripped.most_common())},
        "sufficiency": {
            "decisions": decided, "builder_plan_continuations_excluded": agree["continuation"],
            "value_weights": sufficiency(agree, per_type, disagreements),
            "value_weights_plus_tactical_rules": sufficiency(agree_procedure, per_type_procedure,
                                                             disagreements_procedure)},
        "sample": sample}


# ------------------------------------------------------------ 2: hidden-information invariance

def swap_hidden(game, seat: int, rng: random.Random) -> None:
    others = [p for p in game.players if p.id != seat]
    pool = [r for p in others for r, n in p.resources.items() for _ in range(n)]
    rng.shuffle(pool)
    for p in others:
        count = sum(p.resources.values())
        mine, pool = pool[:count], pool[count:]
        p.resources = {r: mine.count(r) for r in Resource}
    hidden = [c for p in others for c in p.development + p.new_development] + game.development_deck
    rng.shuffle(hidden)
    for p in others:
        n, m = len(p.development), len(p.new_development)
        p.development, p.new_development, hidden = hidden[:n], hidden[n:n + m], hidden[n + m:]
    game.development_deck = hidden
    game.rng = random.Random(rng.random())


def invariance(boards: list[int], every: int) -> dict:
    checked, mismatches, changed_hidden = 0, [], 0
    for board in boards:
        env = SeafarersEnv("base", 3, domestic_trade=False, fast=True)
        game = SeafarersGame("base", 3, seed=board, domestic_trade=False)
        for p in game.players:
            p.is_bot = False
        X.randomize_board(game, board)
        env.game = game
        policies = [BuildPolicy(X.builder_seed(board, s)) for s in range(3)]
        memories = [PublicPlays() for _ in range(3)]
        decision = 0
        while env.actor is not None and env.steps < 3000:
            seat = env.actor
            obs = env.observe()
            known = memories[seat].update(obs)
            if len(obs["action_templates"]) >= 2:
                decision += 1
                if decision % every == 0:
                    def render(environment):
                        o = environment.observe(seat)
                        bodies = []

                        def transport(body):
                            bodies.append(body)
                            return first_choice(body)
                        policy = BriefJevPolicy(transport)
                        policy.memory.counts.update(known)
                        policy.memory.last_step = obs["step"] - 1
                        policy.choose_action(o)
                        return json.dumps([brief_state(o, known), brief_options(o, known), bodies], sort_keys=True)
                    before = render(env)
                    for trial in range(3):
                        twin = deepcopy(env)
                        hidden_before = [dict(p.resources) for p in twin.game.players], list(twin.game.development_deck)
                        swap_hidden(twin.game, seat, random.Random(trial * 7919 + decision))
                        hidden_after = [dict(p.resources) for p in twin.game.players], list(twin.game.development_deck)
                        changed_hidden += hidden_before != hidden_after
                        if render(twin) != before:
                            mismatches.append({"board": board, "step": obs["step"], "trial": trial})
                    checked += 1
            env.step(seat, policies[seat].choose_action(obs))
    return {"positions": checked, "swaps": 3 * checked, "swaps_that_changed_hidden_state": changed_hidden,
            "mismatches": mismatches}


# ------------------------------------------------------------ 5-6: fake full games

class MacroFirstFake(X.FakeJev):
    """Exercise commitments: choose a macro whenever one is offered."""

    def __call__(self, body):
        criteria = body["questions"]["action"]["criteria"]
        macro = next((k for k, v in criteria.items() if isinstance(v, dict) and "; then " in v.get("label", "")), None)
        if macro is None:
            return super().__call__(body)
        self.requests += 1
        return {"model": "fake-offline", "answers": {"action": {
            "type": "choice", "choice": macro, "confidence": 1.0,
            "probabilities": {k: float(k == macro) for k in criteria}}},
            "usage": {"input_tokens": round(X.body_bytes(body) / X.CALIBRATED_BYTES_PER_TOKEN), "output_tokens": 0}}


def fake_games(boards: list[int], arm: str, fake_class) -> list[dict]:
    rows = []
    for board in boards:
        for seat in range(3):
            rows.append(X.play_jev_game(board, seat, arm, fake_class(), max_requests=5000))
    return rows


def game_summary(rows: list[dict]) -> dict:
    games = len(rows)
    requests = [r["requests"] for r in rows]
    return {"games": games, "completed": sum(r["outcome"] == "completed" for r in rows),
            "errors": [r["error"] for r in rows if r["error"]],
            "truncated": sum(r["outcome"] == "truncated" for r in rows),
            "focal_wins": sum(r["won"] for r in rows), "requests_per_game": quantiles(requests),
            "request_bytes_per_request": round(sum(r["request_bytes"] for r in rows) / max(1, sum(requests))),
            "local_macro_steps": sum(r["local_macro_steps"] for r in rows),
            "macros": {k: sum(r["macros"][k] for r in rows) for k in ("completed", "aborted", "in_progress")},
            "cards_discarded_per_game": round(sum(r["cards_discarded"] for r in rows) / games, 1),
            "steps_per_game": quantiles([r["steps"] for r in rows]),
            "seconds_per_game": quantiles([r["seconds"] for r in rows])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=6, help="Builder games for size/sufficiency positions")
    parser.add_argument("--game-boards", type=int, default=4, help="boards x 3 seats fake-JEV games")
    parser.add_argument("--invariance-boards", type=int, default=2)
    parser.add_argument("--invariance-every", type=int, default=6)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    exclude = X.registered_fingerprints()
    boards = X.fresh_boards(CHECK_BOARD_START, args.boards, exclude)
    game_boards = X.fresh_boards(GAME_CHECK_START, args.game_boards, exclude | {b["fingerprint"] for b in boards})
    X.atomic_json(args.output / "layouts.json", [{**b, "split": "positions"} for b in boards]
                  + [{**b, "split": "fake-games"} for b in game_boards])
    positions, builder_games = collect_positions(boards)
    report = {"builder_games": builder_games, **measure_positions(positions)}
    print(json.dumps({k: report[k] for k in ("positions", "sizes_bytes", "sufficiency")}, indent=1), flush=True)
    report["invariance"] = invariance(list(range(INVARIANCE_START, INVARIANCE_START + args.invariance_boards)),
                                      args.invariance_every)
    print("invariance", json.dumps(report["invariance"]), flush=True)
    board_ids = [b["board"] for b in game_boards]
    games = {"brief/max_vp": fake_games(board_ids, "brief", lambda: X.FakeJev("max_vp")),
             "brief/max_vp_income": fake_games(board_ids, "brief", X.FakeJev),
             "raw_state+brief_options/max_vp_income": fake_games(board_ids, "raw_state+brief_options", X.FakeJev),
             "brief/macro_first": fake_games(board_ids, "brief", MacroFirstFake)}
    report["fake_games"] = {k: game_summary(v) for k, v in games.items()}
    print("games", json.dumps(report["fake_games"], indent=1), flush=True)
    # Costs per game at the calibrated 1.7 bytes/token and mean request size.
    # Basis 1: requests in the max_vp_income fake games (A also needs one
    # request per macro step it lacks). Basis 2: multi-option decisions per
    # seat-game on the Builder path, i.e. a competent player's decision count.
    brief = report["fake_games"]["brief/max_vp_income"]
    per_game = brief["requests_per_game"]["mean"]
    raw_per_game = per_game + brief["local_macro_steps"] / brief["games"]
    builder_per_game = len(positions) / (3 * len(builder_games))
    sizes = report["sizes_bytes"]
    report["cost_per_game"] = {
        name: {"median_tokens": round(sizes[name]["median"] / 1.7), "p95_tokens": round(sizes[name]["p95"] / 1.7),
               "fake_requests_per_game": round(n, 1),
               "usd_per_game_fake": round(X.usd(n * sizes[name]["mean"] / 1.7), 5),
               "builder_path_decisions_per_game": round(builder_per_game, 1),
               "usd_per_game_builder_path": round(X.usd(builder_per_game * sizes[name]["mean"] / 1.7), 5)}
        for name, n in (("A", raw_per_game), ("B", per_game), ("C", per_game))}
    report["seconds"] = round(time.perf_counter() - started, 1)
    games_out = args.output / "fake-games.json"
    X.atomic_json(games_out, games)
    X.atomic_json(args.output / "report.json", report)
    print(json.dumps({k: report[k] for k in ("cost_per_game", "distinguishability", "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
