"""Write the six pre-registered seafarers-trader specs (docs/benchmarks/seafarers-trader-2026-12-01.md).

Per map (New Shores, Four Islands), all on the same 250 random boards (same board seed):
  -2t:  2 Seafarers traders + 2 room Builders, every cyclic rotation (config a)
  -ctl: 4 room Builders (paired control; identical rotations dedupe to one game per board)
  -4t:  4 Seafarers traders (config b, stability; one game per board)
"""
import json
from pathlib import Path

TRADER = "catan_engine.trader:seafarers_trader"
BUILDER = "catan_engine.expansion_builder:seafarers_explore"
QUESTION = (
    "Pre-registered in docs/benchmarks/seafarers-trader-2026-12-01.md before running. Seafarers trader = "
    "TradeWrapper(room Builder seafarers_explore, TurnsToBuildNegotiator(seafarers=True)); non-trader = room Builder, "
    "which rejects every offer. Config {config}. Primary: trader win rate minus the same seats' win rate in the "
    "all-Builder control on the same board and dice (= 25% by rotation symmetry), board-clustered bootstrap 95%, "
    "pooled over New Shores + Four Islands; 'traders gain' only if the pooled CI excludes 0 on the positive side. "
    "Also per map, non-trader change, proposals/game, acceptance rate, cards moved; 4T: stability (no truncation, "
    "no error, <=2 offers per turn). No default change from this run.")
LINEUPS = {"2t": [TRADER, TRADER, BUILDER, BUILDER], "ctl": [BUILDER] * 4, "4t": [TRADER] * 4}
CONFIGS = {"2t": "(a) 2 traders + 2 room Builders", "ctl": "(control) 4 room Builders", "4t": "(b) 4 traders"}
MAPS = {"ns": ("new-shores", 2026120101), "fi": ("four-islands", 2026120102)}

root = Path(__file__).resolve().parents[2] / "experiments" / "specs"
for short, (scenario, seed) in MAPS.items():
    for config, lineup in LINEUPS.items():
        name = f"seafarers-trader-{short}4p-{config}"
        spec = {
            "name": name,
            "question": QUESTION.format(config=CONFIGS[config]),
            "primary_metric": "win_rate_excess",
            "rules": {"scenario": scenario, "players": 4, "cities_knights": False, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": 250, "seed": seed},
            "dice_per_board": 1,
            "lineup": lineup,
            "seating": "all_rotations",
            "backend": "python",
            "workers": 3,
            "record": {"replays": True, "decision_timing": False},
            "artifacts": [],
        }
        (root / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")
        print(root / f"{name}.json")
