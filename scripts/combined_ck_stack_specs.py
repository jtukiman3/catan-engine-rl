#!/usr/bin/env python3
"""Write the combined-ck-stack and seafarers-room-setup 3-player guard specs (2026-12-02).

A: docs/benchmarks/combined-ck-stack-2026-12-02.md. B: the 3-player addendum of
docs/benchmarks/seafarers-room-setup-2026-12-02.md.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "specs"
BM = "catan_engine.builder_models:"
CKSTACK, ALLFIXES = BM + "combined_all_fixes_ckstack", BM + "combined_all_fixes"
SEA_ARM, SEA_CONTROL = BM + "seafarers_room_learned_setup", BM + "seafarers_room_control"
BOARDS = 150


def spec(name, scenario, players, cities_knights, mode, seed, lineup, question):
    return {"name": name, "question": question, "primary_metric": "win_rate_excess",
            "rules": {"scenario": scenario, "players": players, "cities_knights": cities_knights, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": mode, "count": BOARDS, "seed": seed}, "dice_per_board": 1,
            "lineup": lineup, "seating": "all_rotations", "backend": "python", "workers": 2,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


A_QUESTION = ("Pre-registered in docs/benchmarks/combined-ck-stack-2026-12-02.md before running. Arm = "
              "combined_all_fixes_ckstack (combined_all_fixes + the ck_room_builder_full C&K options); control = "
              "combined_all_fixes (the combined room Builder). {map} with Cities & Knights, 4 players, {boards}, "
              "2 arm vs 2 control seats, every rotation, 150 x 4 = 600 games. Primary: arm-minus-control seat win "
              "share pooled over NS/FI/Fog (scripts/seafarers_explore_pooled.py, board-clustered bootstrap); PASS "
              "if the pooled 95% CI lower bound > 0.")
B_QUESTION = ("Pre-registered 3-player guard (addendum of docs/benchmarks/seafarers-room-setup-2026-12-02.md) "
              "before running. Arm = seafarers_room_learned_setup x1; control = seafarers_room_control x2. {map}, "
              "3 players, {boards}, every rotation, 150 x 3 = 450 games. Primary: arm-minus-control seat win share "
              "pooled over NS/FI/Oceania (scripts/seafarers_explore_pooled.py); guard holds if the pooled 95% CI "
              "lower bound > -3pp.")
RANDOM, PRINTED = "random boards", "printed map (seed varies ports, dice and fog)"

SPECS = [
    spec("combined-ck-stack-ns4p", "new-shores", 4, True, "random", 2026120621, [CKSTACK, CKSTACK, ALLFIXES, ALLFIXES],
         A_QUESTION.format(map="New Shores", boards=RANDOM)),
    spec("combined-ck-stack-fi4p", "four-islands", 4, True, "random", 2026120622,
         [CKSTACK, CKSTACK, ALLFIXES, ALLFIXES], A_QUESTION.format(map="Four Islands", boards=RANDOM)),
    spec("combined-ck-stack-fog4p", "fog-islands", 4, True, "scenario", 2026120623,
         [CKSTACK, CKSTACK, ALLFIXES, ALLFIXES], A_QUESTION.format(map="Fog Islands", boards=PRINTED)),
    spec("seafarers-room-setup-ns3p", "new-shores", 3, False, "random", 2026120631, [SEA_ARM, SEA_CONTROL, SEA_CONTROL],
         B_QUESTION.format(map="New Shores", boards=RANDOM)),
    spec("seafarers-room-setup-fi3p", "four-islands", 3, False, "random", 2026120632,
         [SEA_ARM, SEA_CONTROL, SEA_CONTROL], B_QUESTION.format(map="Four Islands", boards=RANDOM)),
    spec("seafarers-room-setup-oc3p", "oceania", 3, False, "scenario", 2026120633, [SEA_ARM, SEA_CONTROL, SEA_CONTROL],
         B_QUESTION.format(map="Oceania", boards=PRINTED)),
]

if __name__ == "__main__":
    for s in SPECS:
        (ROOT / f"{s['name']}.json").write_text(json.dumps(s, indent=2) + "\n")
