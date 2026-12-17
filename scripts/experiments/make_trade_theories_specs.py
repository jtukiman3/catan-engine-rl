"""Write the pre-registered trade-theories specs (docs/benchmarks/trade-theories-2026-12-02.md).

Maps: Base 4p (random boards), New Shores 4p and Four Islands 4p (random island-group boards). Every spec of a
map uses the same board seed, so board i and its dice are the same in every spec (paired designs).
  r1  round 1:  1 candidate + 3 TTB traders, all 4 rotations, 250 boards (arms t1l05 t1l10 t2 t3 t4)
  ctl control:  4 TTB traders, 250 boards (rotations dedupe to one game per board)
  b   combos:   as r1 (t1l10_t2 t1l10_t4 t2_t4 t1l10_t2_t4)
  a   λ0 sweep: as r1 (t1l025 t1l20)
  c   ecosystem: 2 candidates + 2 TTB (all rotations) and 4 candidates, 100 boards (t1l10, t1l10_t2)
  d   human proxy: scripted naive human + candidate + 2 plain Builders, all rotations, 100 boards
      (candidates: the TTB trader, t1l10, t1l10_t2)
Usage: python scripts/make_trade_theories_specs.py  (writes experiments/specs/trade-theories/*.json and queue.txt)
"""
import json
from pathlib import Path

MAPS = {"base": ("base", 2026120240), "ns": ("new-shores", 2026120241), "fi": ("four-islands", 2026120242)}
TTB = {"base": "catan_engine.trader:trader_factory", "sea": "catan_engine.trader:seafarers_trader"}
PLAIN = {"base": "builder", "sea": "catan_engine.expansion_builder:seafarers_explore"}
NAIVE = "catan_engine.trade_theories:naive_human"
DOC = "docs/benchmarks/trade-theories-2026-12-02.md"


def family(short):
    return "base" if short == "base" else "sea"


def cand(short, arm):
    return f"catan_engine.trade_theories:{family(short)}_{arm}"


def question(text):
    return (f"Pre-registered in {DOC} before running (branch trade-theories). {text} Primary metrics are the "
            "pre-registered game-dynamics metrics (pace, build tempo, efficiency, who gains from each trade, game "
            "shape; per seat, split candidate / trade partners / non-partners, paired against the same seat in "
            "the control on the same board and dice; scripts/analyze_trade_theories.py). Win-rate change vs the "
            "same seat in control (board-clustered bootstrap 95%) is secondary. No default change from this run.")


def spec(name, short, lineup, boards, text):
    scenario, seed = MAPS[short]
    return {"name": name, "question": question(text), "primary_metric": "win_rate_excess",
            "rules": {"scenario": scenario, "players": 4, "cities_knights": False, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": boards, "seed": seed}, "dice_per_board": 1,
            "lineup": lineup, "seating": "all_rotations", "backend": "python", "workers": 2,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


def build():
    queue = []   # in run order: round 1 -> (b) -> (a) -> (c) -> (d)
    for short in MAPS:
        queue.append(spec(f"trade-theories-ctl-{short}", short, [TTB[family(short)]] * 4, 250,
                          "Control: 4 TTB traders."))
    for stage, arms in (("r1", ["t1l05", "t1l10", "t2", "t3", "t4"]),
                        ("b", ["t1l10_t2", "t1l10_t4", "t2_t4", "t1l10_t2_t4"]),
                        ("a", ["t1l025", "t1l20"])):
        for arm in arms:
            for short in MAPS:
                queue.append(spec(f"trade-theories-{stage}-{short}-{arm}", short,
                                  [cand(short, arm)] + [TTB[family(short)]] * 3, 250,
                                  f"Stage {stage}: 1 candidate ({arm}) + 3 TTB traders, all rotations."))
    for arm in ("t1l10", "t1l10_t2"):
        for short in MAPS:
            queue.append(spec(f"trade-theories-c-{short}-{arm}-2c", short,
                              [cand(short, arm)] * 2 + [TTB[family(short)]] * 2, 100,
                              f"Stage c (ecosystem): 2 candidates ({arm}) + 2 TTB traders, all rotations."))
            queue.append(spec(f"trade-theories-c-{short}-{arm}-4c", short, [cand(short, arm)] * 4, 100,
                              f"Stage c (ecosystem): 4 candidates ({arm}); control = 4 TTB (ctl, first 100 boards)."))
    for name, policy in (("ttb", None), ("t1l10", "t1l10"), ("t1l10_t2", "t1l10_t2")):
        for short in MAPS:
            candidate = TTB[family(short)] if policy is None else cand(short, policy)
            queue.append(spec(f"trade-theories-d-{short}-{name}", short,
                              [NAIVE, candidate, PLAIN[family(short)], PLAIN[family(short)]], 100,
                              f"Stage d (human proxy): scripted naive human (random 1-for-1 offers of a surplus "
                              f"card, rejects everything) + candidate {name} + 2 plain Builders (never accept)."))
    return queue


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "experiments" / "specs" / "trade-theories"
    root.mkdir(parents=True, exist_ok=True)
    queue = build()
    for item in queue:
        (root / f"{item['name']}.json").write_text(json.dumps(item, indent=2) + "\n")
    (root / "queue.txt").write_text("".join(f"{item['name']}\n" for item in queue))
    print(len(queue), "specs in", root)
