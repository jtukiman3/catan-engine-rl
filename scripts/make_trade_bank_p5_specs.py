"""Write the pre-registered trade-bank Phase 5 live-rule specs and queue."""
import json
from pathlib import Path


MAPS = {"base": ("base", 2026120350), "ns": ("new-shores", 2026120351),
        "fi": ("four-islands", 2026120352)}
TTB = {"base": "catan_engine.trader:trader_factory", "sea": "catan_engine.trader:seafarers_trader"}
DOC = "docs/benchmarks/trade-bank-2026-12-02.md, section M2 Phase 5 pre-registration"


def family(short):
    return "base" if short == "base" else "sea"


def candidate(short, arm):
    return f"catan_engine.trade_bank_live:{family(short)}_{arm}"


def question(text):
    return (f"Pre-registered in {DOC} before running. {text} The primary verdict is the candidate's own VP at "
            "round 15 paired against the same control seat, pooled over Base, New Shores, and Four Islands: PASS "
            "requires a non-negative mean and 95% CI lower bound >= -0.05; IMPROVES requires the lower bound > 0. "
            "Win rate, trades per game, per-trade gain split, and strongest-opponent VP are secondary.")


def spec(name, short, lineup, boards, text):
    scenario, seed = MAPS[short]
    return {"name": name, "question": question(text), "primary_metric": "candidate_vp_round_15_change",
            "rules": {"scenario": scenario, "players": 4, "cities_knights": False, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": boards, "seed": seed}, "dice_per_board": 1,
            "lineup": lineup, "seating": "all_rotations", "backend": "python", "workers": 2,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


def build():
    queue = []
    for short in MAPS:
        queue.append(spec(f"trade-bank-p5-ctl-{short}", short, [TTB[family(short)]] * 4, 250,
                          "Control: four TTB traders."))
    for arm in ("lridge", "wrule"):
        for short in MAPS:
            queue.append(spec(f"trade-bank-p5-r-{short}-{arm}", short,
                              [candidate(short, arm)] + [TTB[family(short)]] * 3, 250,
                              f"One {arm} candidate and three TTB traders, all rotations."))
    for arm in ("lridge", "wrule"):
        for short in MAPS:
            queue.append(spec(f"trade-bank-p5-sp-{short}-{arm}", short, [candidate(short, arm)] * 4, 100,
                              f"Four {arm} candidates; control is ctl's first 100 boards."))
    return queue


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "experiments" / "specs" / "trade-bank-p5"
    root.mkdir(parents=True, exist_ok=True)
    queue = build()
    for item in queue:
        (root / f"{item['name']}.json").write_text(json.dumps(item, indent=2) + "\n")
    (root / "queue.txt").write_text("".join(f"{item['name']}\n" for item in queue))
    print(len(queue), "specs in", root)
