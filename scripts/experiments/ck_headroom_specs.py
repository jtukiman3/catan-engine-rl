#!/usr/bin/env python3
"""Write the ck-headroom-2026-12-02 arm specs (docs/benchmarks/ck-headroom-2026-12-02.md).

    python scripts/ck_headroom_specs.py [--smoke OUT.json]
One spec per decision category: 2 hybrid seats vs 2 ck_room_builder seats, all rotations, one shared board
seed (every arm plays the same boards). The knight arm, the costliest, gets fewer boards.
"""
import json
from pathlib import Path
import sys

BOARDS = dict(forced=80, progress=80, trade=80, build=80, knight=60)
SEED = 2026120201


def spec(arm, boards, seed=SEED, name=None):
    return {
        "name": name or f"ck-headroom-{arm}-2026-12-02",
        "question": (f"Pre-registered in docs/benchmarks/ck-headroom-2026-12-02.md (exploratory ranking): oracle "
                     f"substitution for the '{arm}' decision category. ck_headroom.hybrid_{arm} (room Builder; "
                     f"Builder rollouts may overrule it only on {arm} decisions) x2 vs ck_room_builder x2, "
                     f"{boards} random boards x 4 rotations. Primary: hybrid - control win share, board-clustered "
                     f"95% bootstrap. Nothing is promoted."),
        "primary_metric": "win_rate",
        "rules": {"scenario": "base", "players": 4, "cities_knights": True, "target_vp": None,
                  "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
        "boards": {"mode": "random", "count": boards, "seed": seed},
        "dice_per_board": 1,
        "lineup": [f"catan_engine.ck_headroom:hybrid_{arm}"] * 2 + ["catan_engine.builder_models:ck_room_builder"] * 2,
        "seating": "all_rotations", "backend": "rust", "workers": 3,
        "record": {"replays": False, "decision_timing": True}, "artifacts": []}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        Path(sys.argv[2]).write_text(json.dumps(spec("build", 1, 2026120299, "ck-headroom-smoke"), indent=2) + "\n")
        return
    root = Path(__file__).resolve().parents[2] / "experiments" / "specs"
    for arm, boards in BOARDS.items():
        (root / f"ck-headroom-{arm}-2026-12-02.json").write_text(json.dumps(spec(arm, boards), indent=2) + "\n")


if __name__ == "__main__":
    main()
