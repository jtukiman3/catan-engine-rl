"""Round-2 Confirmation Benchmarks (fresh seeds 9400000000+) + Rollout Continuation-Bias Proof + Stage 3A."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from catan_engine.builder_models import ck_room_builder_full, ck_room_mcts, combined_all_fixes
from catan_engine.carbon_policies import ck_carbon, ck_carbon_play_only, ck_carbon_search_v3, combined_carbon, seafarers_carbon
from catan_engine.ck_decision_bank import evaluate_policies_on_bank, mine_ck_points
from catan_engine.ck_value import CKValueEvaluator

from run_carbon_benchmarks import _bootstrap_diff, _build_tasks, _play_task
import run_stage3a_studies


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1/3 Testing Rollout Continuation-Policy Bias on C&K Decision Bank ===", flush=True)
    evaluator = CKValueEvaluator.load("src/catan_engine/models/ck-value-mlp-v1.npz")
    pts = mine_ck_points(ck_room_builder_full, [ck_carbon_play_only], boards=20, seed_base=9400000100, max_per_game=6)
    under_old_rollout = evaluate_policies_on_bank(
        pts, {"ck_room_builder_full": ck_room_builder_full, "ck_carbon_play_only": ck_carbon_play_only},
        ck_room_builder_full, evaluator, determinizations=6, horizon_rounds=6,
    )
    under_new_rollout = evaluate_policies_on_bank(
        pts, {"ck_room_builder_full": ck_room_builder_full, "ck_carbon_play_only": ck_carbon_play_only},
        ck_carbon_play_only, evaluator, determinizations=6, horizon_rounds=6,
    )
    print("Under OLD continuation rollout:", under_old_rollout["contrasts"], flush=True)
    print("Under SELF-CONSISTENT continuation rollout:", under_new_rollout["contrasts"], flush=True)

    print("=== 2/3 Running Round-2 Confirmation Benchmarks on Fresh Seeds (9400001000+) ===", flush=True)
    studies = [
        # Fresh 600-game 2v2 confirmation of repaired SmartSetup + Carbon v2 vs ck_room_builder_full!
        ("r2_ck4p_2v2_primary", _build_tasks(
            "r2_ck4p_2v2_primary", "base", 4, True,
            ["ck_carbon", "ck_room_builder_full", "ck_carbon", "ck_room_builder_full"],
            boards=150, seed_base=9400001000), "ck_carbon", "ck_room_builder_full"),
        # Fresh 400-game 2v2 confirmation of ck_carbon_play_only v2 vs ck_room_builder_full!
        ("r2_ck4p_2v2_play_only", _build_tasks(
            "r2_ck4p_2v2_play_only", "base", 4, True,
            ["ck_carbon_play_only", "ck_room_builder_full", "ck_carbon_play_only", "ck_room_builder_full"],
            boards=100, seed_base=9400002000), "ck_carbon_play_only", "ck_room_builder_full"),
        # Fresh 400-game 3v1 ESS confirmation!
        ("r2_ck4p_3v1_ess", _build_tasks(
            "r2_ck4p_3v1_ess", "base", 4, True,
            ["ck_carbon", "ck_carbon", "ck_carbon", "ck_room_builder_full"],
            boards=100, seed_base=9400003000), "ck_carbon", "ck_room_builder_full"),
        # Fresh 240-game SearchPolicyV3 (repaired SmartSetup + Aqueduct leaf) vs Room MCTS v2!
        ("r2_ck4p_search_v3_vs_mcts_v2", _build_tasks(
            "r2_ck4p_search_v3_vs_mcts_v2", "base", 4, True,
            ["ck_carbon_search_v3", "ck_room_mcts", "ck_carbon_search_v3", "ck_room_mcts"],
            boards=60, seed_base=9400004000), "ck_carbon_search_v3", "ck_room_mcts"),
        # Fresh 400-game Combined (NS + Fog C&K) v2 confirmation!
        ("r2_combined_4p_pooled", (
            _build_tasks("r2_combined_4p_pooled", "new-shores", 4, True,
                         ["combined_carbon", "combined_all_fixes", "combined_carbon", "combined_all_fixes"],
                         boards=50, seed_base=9400005000)
            + [dict(t, board=t["board"] + 50) for t in _build_tasks(
                "r2_combined_4p_pooled", "fog-islands", 4, True,
                ["combined_carbon", "combined_all_fixes", "combined_carbon", "combined_all_fixes"],
                boards=50, seed_base=9400005500)]
        ), "combined_carbon", "combined_all_fixes"),
        # Fresh 480-game Seafarers (NS + FI + Fog) v2 confirmation!
        ("r2_seafarers_4p_pooled", (
            _build_tasks("r2_seafarers_4p_pooled", "new-shores", 4, False,
                         ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                         boards=40, seed_base=9400006000)
            + [dict(t, board=t["board"] + 40) for t in _build_tasks(
                "r2_seafarers_4p_pooled", "four-islands", 4, False,
                ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                boards=40, seed_base=9400006400)]
            + [dict(t, board=t["board"] + 80) for t in _build_tasks(
                "r2_seafarers_4p_pooled", "fog-islands", 4, False,
                ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                boards=40, seed_base=9400006800)]
        ), "seafarers_carbon", "seafarers_room_default"),
    ]

    all_tasks = [t for _, tasks, _, _ in studies for t in tasks]
    by_study = defaultdict(list)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row, task in zip(pool.map(_play_task, all_tasks, chunksize=8), all_tasks):
            by_study[task["study"]].append(row)

    r2_summaries = {}
    for name, _, cand, ref in studies:
        res = _bootstrap_diff(by_study[name], cand, ref)
        r2_summaries[name] = res
        print(f"[{name}] {cand} vs {ref}: h2h={res['h2h_diff_pp']:+.2f}pp {res['h2h_ci95_pp']} | "
              f"excess={res['cand_excess_pp']:+.2f}pp", flush=True)

    Path("work/carbon_round2_confirmation.json").write_text(json.dumps({
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "continuation_bias_check": {
            "old_rollout": under_old_rollout["contrasts"],
            "self_consistent_rollout": under_new_rollout["contrasts"],
        },
        "round2_studies": r2_summaries,
    }, indent=2))

    print("=== 3/3 Running Stage 3A Two-Round Trader Arena & 5-6p Paired-Turn Study ===", flush=True)
    run_stage3a_studies.main()
    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
