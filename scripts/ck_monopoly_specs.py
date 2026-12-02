#!/usr/bin/env python3
"""Write the ck-progress-rule-2026-12-02 specs (docs/benchmarks/ck-progress-rule-2026-12-02.md)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "specs"
ARM = "catan_engine.builder_models:ck_room_builder_monopoly"
CONTROL = "catan_engine.builder_models:ck_room_builder"


def spec(name, players, boards, seed, lineup, question):
    return {"name": name, "question": question, "primary_metric": "win_rate",
            "rules": {"scenario": "base", "players": players, "cities_knights": True, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": boards, "seed": seed}, "dice_per_board": 1,
            "lineup": lineup, "seating": "all_rotations", "backend": "rust", "workers": 4,
            "record": {"replays": False, "decision_timing": False}, "artifacts": []}


SPECS = [
    spec("ck-monopoly-4p-2026-12-02", 4, 1000, 2026120210, [ARM, ARM, CONTROL, CONTROL],
         "OFFICIAL, pre-registered in docs/benchmarks/ck-progress-rule-2026-12-02.md: ck_room_builder_monopoly "
         "(room Builder + monopoly_policy='holdings') x2 vs ck_room_builder x2, 4 players, 1000 fresh random boards "
         "x 4 rotations = 4000 games. Primary: arm - control win share per seat-game, board-clustered 95% "
         "bootstrap; PASS if the CI lower bound > 0. Nothing is promoted."),
    spec("ck-monopoly-guard3p-2026-12-02", 3, 600, 2026120220, [ARM, CONTROL, CONTROL],
         "GUARD, pre-registered in docs/benchmarks/ck-progress-rule-2026-12-02.md: ck_room_builder_monopoly x1 vs "
         "ck_room_builder x2, 3 players, 600 fresh random boards x 3 rotations = 1800 games. Guard holds if the "
         "board-bootstrap 95% CI lower bound > -3pp."),
    spec("ck-monopoly-expected-4p-2026-12-02", 4, 1000, 2026120230,
         [ARM + "_expected", ARM + "_expected", CONTROL, CONTROL],
         "FOLLOW-UP, pre-registered in docs/benchmarks/ck-progress-rule-2026-12-02.md after a Codex review: "
         "ck_room_builder_monopoly_expected (monopoly_policy='expected': estimated rather than upper-bound take) x2 "
         "vs ck_room_builder x2, 4 players, 1000 fresh random boards x 4 rotations = 4000 games. PASS if the "
         "board-bootstrap 95% CI lower bound > 0."),
]

if __name__ == "__main__":
    for s in SPECS:
        (ROOT / f"{s['name']}.json").write_text(json.dumps(s, indent=2) + "\n")
