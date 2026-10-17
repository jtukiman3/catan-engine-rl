"""Initial placement rung 2: setup settlements chosen by the fitted per-mode win model.

``LearnedSetup`` wraps a post-setup policy. On ``setup_settlement`` it scores
each legal vertex by ``w . phi``, where ``phi`` is the seat's opening features
(``initial_placement.setup_features``, the code that extracts training rows)
computed on the view with the settlement hypothetically placed (in C&K the
seat's second placement is a city), and ``w`` are the fitted win-model
coefficients for the mode without the setup-position dummies. It takes the
argmax, ties broken by its own seeded RNG. Setup routes and every other
decision go unchanged to the wrapped policy.

Weights are small versioned JSON files written by
``python -m catan_engine.initial_placement_fit export`` and kept in
``initial_placement_weights/``. Factories (``module:factory`` names for
experiment specs) fix the mode, the weights and the wrapped room bot, and
refuse to play another mode; ``room_*`` factories are the unchanged room bot
under the same mode guard, the control arm.

``summarize`` reads the per-seat rows that ``initial_placement extract`` writes
for a head-to-head run and reports learned minus current: win rate, VP at
round 19, first new-island turn, cities lost to barbarians, and how often an
opening falls outside the training data's per-resource pip range.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

from .initial_placement import RESOURCES, game_mode, setup_features

WEIGHTS_FORMAT = "catan-initial-placement-weights"
WEIGHTS_VERSION = 1
WEIGHTS_DIR = Path(__file__).with_name("initial_placement_weights")
# Features the wrapper may weight: the fit's schema without the setup-position dummies.
SCORED_FEATURES = (
    [f"pips_{r}" for r in (*RESOURCES, "gold")]
    + [f"city_pips_{t}" for t in ("hills", "forest", "pasture", "fields", "mountains", "gold")]
    + ["distinct_resources", "duplicate_numbers", "port_3to1", "port_2to1_any", "port_2to1_matching",
       "sea_access", "island_distance", "island_reachable"]
)
POSITION_FEATURES = ("pos_1", "pos_2", "pos_3")
TIE_SALT = 0x1EA2D  # the wrapper's tie-break stream, separate from the wrapped policy's
TIE_TOLERANCE = 1e-9
SUPPORT_FEATURES = tuple(f"pips_{r}" for r in RESOURCES) + ("total_pips",)


def load_weights(source: str | Path, mode: str | None = None) -> dict[str, Any]:
    """A validated weights file: a name in ``WEIGHTS_DIR`` (without ``.json``) or a path."""
    path = Path(source)
    if path.suffix != ".json":
        path = WEIGHTS_DIR / f"{source}.json"
    data = json.loads(path.read_text())
    if data.get("format") != WEIGHTS_FORMAT or data.get("version") != WEIGHTS_VERSION:
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} v{WEIGHTS_VERSION} file")
    if mode is not None and data.get("mode") != mode:
        raise ValueError(f"{path}: weights are for {data.get('mode')!r} games, not {mode!r}")
    unknown = sorted(set(data["weights"]) - set(SCORED_FEATURES))
    if unknown:
        raise ValueError(f"{path}: unknown or excluded features {unknown}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in data["weights"].values()):
        raise ValueError(f"{path}: weights must be finite numbers")
    return data


def hypothetical_view(view: dict[str, Any], vertex: str) -> dict[str, Any]:
    """``view`` with the seat's next setup piece on ``vertex``, as the engine would place it.

    The engine's setup settlement is a city in the second round of a C&K game
    (``SeafarersGame._act_setup_settlement``); a seat holds one building then.
    Only ``buildings`` changes, which is everything ``setup_features`` reads
    that a placement changes.
    """
    seat = view["you"]["id"]
    own = sum(b["owner"] == seat for b in view["buildings"].values())
    city = "cities_knights" in view.get("expansions", []) and own == 1
    buildings = dict(view["buildings"])
    buildings[vertex] = {"owner": seat, "kind": "CITY" if city else "SETTLEMENT"}
    return {**view, "buildings": buildings}


def own_setup(view: dict[str, Any]) -> tuple[list[str], list[tuple[str, str]]]:
    """The seat's placements and routes so far.

    The order of placements only feeds ``settle1_pips``/``settle2_pips`` and
    ``second_is_city``, which the wrapper never weights (the city's pips come
    from the building kind on each vertex).
    """
    seat = view["you"]["id"]
    placements = [x for x, b in view["buildings"].items() if b["owner"] == seat]
    routes = [(e, r["kind"]) for e, r in view["routes"].items() if r["owner"] == seat]
    return placements, routes


def opening_features(view: dict[str, Any], vertex: str) -> dict[str, Any]:
    """The seat's setup features with its next settlement on ``vertex`` (the training-row code)."""
    placements, routes = own_setup(view)
    return setup_features(hypothetical_view(view, vertex), view["you"]["id"], [*placements, vertex], routes)


def score(weights: dict[str, float], features: dict[str, Any]) -> float:
    return float(sum(w * features[name] for name, w in weights.items()))


class LearnedSetup:
    """Argmax of the fitted win model over setup settlements; everything else delegated."""

    def __init__(self, policy: Any, seed: int, weights: str | Path | dict[str, Any], *, mode: str | None = None):
        self.policy, self.mode = policy, mode
        self.weights_file = weights if isinstance(weights, dict) else load_weights(weights, mode)
        self.weights = dict(self.weights_file["weights"])
        self.rng = random.Random(seed ^ TIE_SALT)
        self.log: list[dict[str, Any]] = []  # in-process record of this seat's chosen openings

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        if self.mode is not None:
            actual = game_mode(view)
            if actual != self.mode:
                raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        templates = observation["action_templates"]
        if templates and all(a["type"] == "setup_settlement" for a in templates):
            scored = []
            for action in templates:
                features = opening_features(view, action["vertex"])
                scored.append((score(self.weights, features), action, features))
            best = max(s for s, _, _ in scored)
            ties = sorted((item for item in scored if item[0] >= best - TIE_TOLERANCE), key=lambda t: t[1]["vertex"])
            value, action, features = ties[0] if len(ties) == 1 else self.rng.choice(ties)
            self.log.append({"type": "setup_settlement", "vertex": action["vertex"], "score": value,
                             "candidates": len(scored), "ties": len(ties), "features": features})
            return dict(action)
        return self.policy.choose_action(observation)

    def __getattr__(self, name: str) -> Any:  # cost() and other wrapped-policy introspection
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)


class ModeGuard:
    """The wrapped policy unchanged, refusing games of another mode (the control arm)."""

    def __init__(self, policy: Any, mode: str):
        self.policy, self.mode = policy, mode

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        actual = game_mode(observation["view"])
        if actual != self.mode:
            raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        return self.policy.choose_action(observation)

    def __getattr__(self, name: str) -> Any:
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)


# ----- factories -----

def _room(mode: str, seed: int):
    from .initial_placement import _room_builder
    return _room_builder(mode, seed)


def _learned(mode: str, weights: str, seed: int) -> LearnedSetup:
    return LearnedSetup(_room(mode, seed), seed, weights, mode=mode)


def learned_base_builder(seed: int) -> LearnedSetup:
    return _learned("base", "base-builder", seed)


def learned_ck_builder(seed: int) -> LearnedSetup:
    return _learned("ck", "ck-builder", seed)


def learned_seafarers_builder(seed: int) -> LearnedSetup:
    """Weights fitted on the fixed New Shores layout (rung 1)."""
    return _learned("seafarers", "seafarers-builder", seed)


def learned_seafarers_builder_random(seed: int) -> LearnedSetup:
    """Weights fitted on random New Shores boards (rung 2)."""
    return _learned("seafarers", "seafarers-builder-random", seed)


def learned_combined_builder(seed: int) -> LearnedSetup:
    return _learned("combined", "combined-builder", seed)


def learned_combined_builder_random(seed: int) -> LearnedSetup:
    return _learned("combined", "combined-builder-random", seed)


def room_base_builder(seed: int) -> ModeGuard:
    return ModeGuard(_room("base", seed), "base")


def room_ck_builder(seed: int) -> ModeGuard:
    return ModeGuard(_room("ck", seed), "ck")


def room_seafarers_builder(seed: int) -> ModeGuard:
    return ModeGuard(_room("seafarers", seed), "seafarers")


def room_combined_builder(seed: int) -> ModeGuard:
    return ModeGuard(_room("combined", seed), "combined")


# ----- head-to-head summary from extracted per-seat rows -----

def _float(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def _bootstrap(boards: list[Any], per_board: dict[Any, list[float]], statistic, draws: int, seed: int):
    """Percentile 95% CI of ``statistic(summed per-board vectors)`` over board resamples."""
    import numpy as np
    keys = sorted(per_board)
    matrix = np.array([per_board[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
                       for _ in range(draws)])
    values = statistic((counts @ matrix).T)
    values = values[np.isfinite(values)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else [None, None]


def summarize(rows_path: str | Path, support: str | Path | dict[str, Any], *, learned: str = "learned_",
              draws: int = 2000, seed: int = 20261018) -> dict[str, Any]:
    """Learned minus current for one head-to-head run, from ``extract`` rows; board-clustered CIs.

    Each board's rotations play the same board and dice seeds, so differences
    are paired within a board; resampling whole boards respects that.
    """
    import numpy as np
    with open(rows_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = support if isinstance(support, dict) else load_weights(support)
    limits = {name: data["support"][name]["p99"] for name in SUPPORT_FEATURES}
    games: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        games.setdefault(row["task_id"], []).append(row)
    # Per board sums: 0-2 learned/current win share and decided games; 3-5 learned/current mean VP at
    # round 19 and games with it; 6-8 learned/current mean cities lost and games; 9-12 learned seats on a
    # new island and their first-island turns, then the same for current; 13-14 learned/current seats.
    per_board: dict[Any, list[float]] = {}
    out_of_support = {"learned": {k: 0 for k in (*limits, "any_resource")},
                      "current": {k: 0 for k in (*limits, "any_resource")}}
    seats = {"learned": 0, "current": 0}
    for task_id, seat_rows in games.items():
        arm = ["learned" if learned in r["policy"] else "current" for r in seat_rows]
        n_l, n_c = arm.count("learned"), arm.count("current")
        if not n_l or not n_c:
            raise ValueError(f"game {task_id} does not have both arms")
        acc = per_board.setdefault(seat_rows[0]["board_index"], [0.0] * 15)
        won = [int(r["won"]) for r in seat_rows]
        if sum(won) == 1:
            acc[0] += sum(w for w, a in zip(won, arm) if a == "learned") / n_l
            acc[1] += sum(w for w, a in zip(won, arm) if a == "current") / n_c
            acc[2] += 1
        vp = [_float(r["vp_round19"]) for r in seat_rows]
        if all(v is not None for v in vp):
            acc[3] += sum(v for v, a in zip(vp, arm) if a == "learned") / n_l
            acc[4] += sum(v for v, a in zip(vp, arm) if a == "current") / n_c
            acc[5] += 1
        pillaged = [int(r["cities_pillaged"]) for r in seat_rows]
        acc[6] += sum(p for p, a in zip(pillaged, arm) if a == "learned") / n_l
        acc[7] += sum(p for p, a in zip(pillaged, arm) if a == "current") / n_c
        acc[8] += 1
        for r, a in zip(seat_rows, arm):
            turn = _float(r["first_new_island_turn"])
            base = 9 if a == "learned" else 11
            if turn is not None:
                acc[base] += 1
                acc[base + 1] += turn
            acc[13 if a == "learned" else 14] += 1
            seats[a] += 1
            over = [name for name, limit in limits.items() if float(r[name]) > limit]
            for name in over:
                out_of_support[a][name] += 1
            out_of_support[a]["any_resource"] += any(name != "total_pips" for name in over)
    boards = sorted(per_board)
    total = np.array([per_board[b] for b in boards]).sum(axis=0)
    safe = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)
    metrics = {
        "win_rate_diff": (lambda t: safe(t[0] - t[1], t[2])),
        "vp_round19_diff": (lambda t: safe(t[3] - t[4], t[5])),
        "cities_pillaged_diff": (lambda t: safe(t[6] - t[7], t[8])),
        "new_island_reached_diff": (lambda t: safe(t[9], t[13]) - safe(t[11], t[14])),
        "first_new_island_turn_diff": (lambda t: safe(t[10], t[9]) - safe(t[12], t[11])),
    }
    result: dict[str, Any] = {"rows": str(rows_path), "games": len(games), "boards": len(boards),
                              "decided_games": int(total[2]), "vp_round19_games": int(total[5]),
                              "bootstrap_draws": draws, "seed": seed,
                              "arms": {"learned": {"win_rate": float(total[0] / total[2]) if total[2] else None,
                                                   "vp_round19": float(total[3] / total[5]) if total[5] else None,
                                                   "cities_pillaged": float(total[6] / total[8]),
                                                   "new_island_reached": float(total[9] / total[13]),
                                                   "first_new_island_turn": float(total[10] / total[9]) if total[9] else None},
                                       "current": {"win_rate": float(total[1] / total[2]) if total[2] else None,
                                                   "vp_round19": float(total[4] / total[5]) if total[5] else None,
                                                   "cities_pillaged": float(total[7] / total[8]),
                                                   "new_island_reached": float(total[11] / total[14]),
                                                   "first_new_island_turn": float(total[12] / total[11]) if total[11] else None}}}
    for i, (name, fn) in enumerate(metrics.items()):
        estimate = fn(total[:, None])[0]
        ci = _bootstrap(boards, per_board, fn, draws, seed + i)
        result[name] = {"estimate": None if not np.isfinite(estimate) else float(estimate), "ci95": ci}
    result["support_p99"] = limits
    result["out_of_support_rate"] = {a: {k: v / seats[a] for k, v in counts.items()}
                                     for a, counts in out_of_support.items()}
    return result


def format_summary(result: dict[str, Any], title: str = "") -> str:
    fmt = lambda x, d=3: "-" if x is None else f"{x:+.{d}f}"
    lines = [f"### {title}" if title else "", "",
             f"{result['games']} games on {result['boards']} boards ({result['decided_games']} decided).", "",
             "| metric | learned | current | learned - current [board-bootstrap 95%] |", "|---|---|---|---|"]
    names = {"win_rate": "win rate", "vp_round19": "VP at round 19", "cities_pillaged": "cities lost to barbarians",
             "new_island_reached": "reached a new island", "first_new_island_turn": "first new-island turn (if reached)"}
    for key, label in names.items():
        diff = result[f"{key}_diff"]
        lo, hi = diff["ci95"]
        a, b = result["arms"]["learned"][key], result["arms"]["current"][key]
        lines.append(f"| {label} | {'-' if a is None else f'{a:.3f}'} | {'-' if b is None else f'{b:.3f}'} | "
                     f"{fmt(diff['estimate'])} [{fmt(lo)}, {fmt(hi)}] |")
    lines += ["", "Openings above the training data's 99th percentile (share of seat-games):", "",
              "| arm | " + " | ".join(SUPPORT_FEATURES) + " | any resource |", "|---" * (len(SUPPORT_FEATURES) + 2) + "|"]
    for arm, rates in result["out_of_support_rate"].items():
        lines.append(f"| {arm} | " + " | ".join(f"{rates[k]:.3f}" for k in (*SUPPORT_FEATURES, "any_resource")) + " |")
    lines.append("| p99 | " + " | ".join(f"{result['support_p99'][k]:g}" for k in SUPPORT_FEATURES) + " | |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sm = sub.add_parser("summarize", help="learned minus current from a head-to-head run's extracted rows")
    sm.add_argument("rows", help="rows CSV from `python -m catan_engine.initial_placement extract`")
    sm.add_argument("--weights", required=True, help="the learned arm's weights file (name or path; holds the support)")
    sm.add_argument("--output", required=True, help="JSON output; a .md table is written next to it")
    sm.add_argument("--title", default="")
    sm.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    result = summarize(args.rows, args.weights, draws=args.draws)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    output.with_suffix(".md").write_text(format_summary(result, args.title))
    print(format_summary(result, args.title))
    return 0


if __name__ == "__main__":
    sys.exit(main())
