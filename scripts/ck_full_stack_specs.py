#!/usr/bin/env python3
"""Write the ck-full-stack-2026-12-02 specs (docs/benchmarks/ck-full-stack-2026-12-02.md)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "specs"
FULL = "catan_engine.builder_models:ck_room_builder_full"
ROOM = "catan_engine.builder_models:ck_room_builder"
MONOPOLY = "catan_engine.builder_models:ck_room_builder_monopoly"


def spec(name, players, boards, seed, lineup, question):
    return {"name": name, "question": question, "primary_metric": "win_rate",
            "rules": {"scenario": "base", "players": players, "cities_knights": True, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": boards, "seed": seed}, "dice_per_board": 1,
            "lineup": lineup, "seating": "all_rotations", "backend": "rust", "workers": 2,
            "record": {"replays": False, "decision_timing": False}, "artifacts": []}


SPECS = [
    spec("ck-full-stack-4p-2026-12-02", 4, 1000, 2026120571, [FULL, FULL, ROOM, ROOM],
         "OFFICIAL PRIMARY, pre-registered in docs/benchmarks/ck-full-stack-2026-12-02.md: ck_room_builder_full "
         "(ck-stack options + monopoly_policy='holdings') x2 vs ck_room_builder x2, 4 players, 1000 fresh random "
         "boards x 4 rotations = 4000 games. Arm - control win share per seat-game, board-clustered 95% bootstrap; "
         "PASS if the CI lower bound > 0. Key question: is the point estimate above +3.3pp (monopoly alone)? "
         "Nothing is promoted."),
    spec("ck-full-stack-vs-monopoly-4p-2026-12-02", 4, 600, 2026120581, [FULL, FULL, MONOPOLY, MONOPOLY],
         "SECONDARY, pre-registered in docs/benchmarks/ck-full-stack-2026-12-02.md: ck_room_builder_full x2 vs "
         "ck_room_builder_monopoly x2, 4 players, 600 fresh random boards x 4 rotations = 2400 games: what the "
         "ck-stack options add on top of monopoly_policy='holdings'. Reported with its board-bootstrap 95% CI."),
    spec("ck-full-stack-guard3p-2026-12-02", 3, 600, 2026120591, [FULL, ROOM, ROOM],
         "GUARD, pre-registered in docs/benchmarks/ck-full-stack-2026-12-02.md: ck_room_builder_full x1 vs "
         "ck_room_builder x2, 3 players, 600 fresh random boards x 3 rotations = 1800 games. Guard holds if the "
         "board-bootstrap 95% CI lower bound > -3pp."),
]

if __name__ == "__main__":
    for s in SPECS:
        (ROOT / f"{s['name']}.json").write_text(json.dumps(s, indent=2) + "\n")
