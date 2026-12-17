"""Run Stage 3C/3B multi-ecology benchmarks + C&K Decision Bank on fresh seeds."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np

from catan_engine import headless
from catan_engine.builder_models import ck_room_builder_full, ck_room_mcts, combined_all_fixes, playable_builder
from catan_engine.builder_params import port_route_tuned
from catan_engine.carbon_policies import (
    base_carbon, ck_carbon, ck_carbon_cards_only, ck_carbon_play_only,
    ck_carbon_search_v3, combined_carbon, seafarers_carbon, treasure_islands_carbon,
)
from catan_engine.ck_decision_bank import evaluate_policies_on_bank, mine_ck_points
from catan_engine.ck_value import CKValueEvaluator
from catan_engine.sparring import ck_knight_punisher, ck_metro_rusher


def _ti_baseline(seed: int):
    return playable_builder("treasure-islands", ["seafarers"], seed)


def _ns_baseline(seed: int):
    return playable_builder("new-shores", ["seafarers"], seed)


POLICY_REGISTRY: dict[str, Callable[[int], Any]] = {
    "ck_room_builder_full": ck_room_builder_full,
    "ck_carbon": ck_carbon,
    "ck_carbon_play_only": ck_carbon_play_only,
    "ck_carbon_cards_only": ck_carbon_cards_only,
    "ck_room_mcts": ck_room_mcts,
    "ck_carbon_search_v3": ck_carbon_search_v3,
    "ck_metro_rusher": ck_metro_rusher,
    "ck_knight_punisher": ck_knight_punisher,
    "combined_all_fixes": combined_all_fixes,
    "combined_carbon": combined_carbon,
    "seafarers_room_default": _ns_baseline,
    "seafarers_carbon": seafarers_carbon,
    "ti_room_default": _ti_baseline,
    "ti_carbon": treasure_islands_carbon,
    "port_route_tuned": port_route_tuned,
    "base_carbon": base_carbon,
}


def _play_task(task: dict[str, Any]) -> dict[str, Any]:
    scenario = task["scenario"]
    players = task["players"]
    ck = task["ck"]
    backend = task["backend"]
    board_seed = task["board_seed"]
    game_seed = task["game_seed"]
    lineup_names = task["lineup"]

    env_kwargs: dict[str, Any] = dict(
        cities_knights=ck, domestic_trade=False, backend=backend, max_steps=4500,
    )
    if board_seed is not None:
        env_kwargs["board_seed"] = board_seed
    env = headless.make_env(scenario, players, **env_kwargs)
    obs = env.reset(seed=game_seed)
    bots = [POLICY_REGISTRY[name](game_seed * 1009 + seat) for seat, name in enumerate(lineup_names)]

    bank_trades_4to1 = Counter()
    while env.actor is not None and not env.truncated:
        actor = env.actor
        action = bots[actor].choose_action(obs)
        if action.get("type") == "maritime_trade" and action.get("ratio", 4) >= 3:
            bank_trades_4to1[lineup_names[actor]] += 1
        obs = env.step(actor, action)["observation"]

    winner = env.game.winner
    v0 = env.game.view(0)
    scores = (list(env.game.native.scores(True)) if hasattr(env.game, "native")
              else [env.game._score(i, True) for i in range(players)])
    return {
        "board": task["board"],
        "rot": task["rot"],
        "seats": lineup_names,
        "completed": winner is not None and not env.truncated,
        "winner": winner,
        "winner_policy": lineup_names[winner] if winner is not None else None,
        "scores": scores,
        "turns": v0.get("turn", 0),
        "fingerprint": env.fingerprint(),
        "bank_3or4to1": dict(bank_trades_4to1),
    }


def _bootstrap_diff(rows: list[dict[str, Any]], cand: str, ref: str, draws: int = 5000) -> dict[str, Any]:
    decided = [r for r in rows if r["completed"]]
    boards = sorted({r["board"] for r in decided})
    # Check diverged boards across rotations
    by_board_sigs: dict[int, set[str]] = defaultdict(set)
    by_board_cnt: Counter = Counter()
    for r in decided:
        by_board_sigs[r["board"]].add(r["fingerprint"])
        by_board_cnt[r["board"]] += 1
    diverged_games = sum(by_board_cnt[b] for b in boards if len(by_board_sigs[b]) > 1 or by_board_cnt[b] == 1)

    def _stats_on(subset: list[dict[str, Any]]) -> tuple[float, float, float]:
        sg_c = sum(r["seats"].count(cand) for r in subset)
        w_c = sum(r["winner_policy"] == cand for r in subset)
        sg_r = sum(r["seats"].count(ref) for r in subset)
        w_r = sum(r["winner_policy"] == ref for r in subset)
        rc = w_c / sg_c if sg_c else 0.0
        rr = w_r / sg_r if sg_r else 0.0
        return rc, rr, rc - rr

    rc, rr, diff = _stats_on(decided)
    n_players = len(decided[0]["seats"]) if decided else 4
    fair = 1.0 / n_players

    by_board_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in decided:
        by_board_rows[r["board"]].append(r)

    rng = random.Random(20261204)
    boot_diffs = []
    boot_excess = []
    for _ in range(draws):
        sampled = rng.choices(boards, k=len(boards))
        c_wins = c_sg = r_wins = r_sg = 0
        for b in sampled:
            for row in by_board_rows[b]:
                c_sg += row["seats"].count(cand)
                r_sg += row["seats"].count(ref)
                if row["winner_policy"] == cand:
                    c_wins += 1
                elif row["winner_policy"] == ref:
                    r_wins += 1
        p_c = c_wins / c_sg if c_sg else 0.0
        p_r = r_wins / r_sg if r_sg else 0.0
        boot_diffs.append(p_c - p_r)
        boot_excess.append(p_c - fair)
    boot_diffs.sort()
    boot_excess.sort()
    lo_d, hi_d = boot_diffs[int(0.025 * draws)], boot_diffs[int(0.975 * draws)]
    lo_e, hi_e = boot_excess[int(0.025 * draws)], boot_excess[int(0.975 * draws)]

    vp_c = [r["scores"][i] for r in decided for i, s in enumerate(r["seats"]) if s == cand]
    vp_r = [r["scores"][i] for r in decided for i, s in enumerate(r["seats"]) if s == ref]
    bt_c = sum(r["bank_3or4to1"].get(cand, 0) for r in decided) / max(1, sum(r["seats"].count(cand) for r in decided))
    bt_r = sum(r["bank_3or4to1"].get(ref, 0) for r in decided) / max(1, sum(r["seats"].count(ref) for r in decided))

    return {
        "games": len(decided),
        "truncated": len(rows) - len(decided),
        "diverged_games": diverged_games,
        "boards": len(boards),
        "candidate": cand,
        "reference": ref,
        "cand_win_rate": round(rc, 4),
        "ref_win_rate": round(rr, 4),
        "cand_excess_pp": round(100 * (rc - fair), 2),
        "cand_excess_ci95_pp": [round(100 * lo_e, 2), round(100 * hi_e, 2)],
        "h2h_diff_pp": round(100 * diff, 2),
        "h2h_ci95_pp": [round(100 * lo_d, 2), round(100 * hi_d, 2)],
        "cand_mean_vp": round(float(np.mean(vp_c)), 2) if vp_c else 0.0,
        "ref_mean_vp": round(float(np.mean(vp_r)), 2) if vp_r else 0.0,
        "mean_turns": round(float(np.mean([r["turns"] for r in decided])), 1) if decided else 0.0,
        "cand_3or4to1_trades_per_seat": round(bt_c, 2),
        "ref_3or4to1_trades_per_seat": round(bt_r, 2),
    }


def _build_tasks(name: str, scenario: str, players: int, ck: bool, lineup: list[str],
                 boards: int, seed_base: int, backend: str = "rust", random_board: bool = True) -> list[dict[str, Any]]:
    tasks = []
    for b in range(boards):
        b_seed = (seed_base + b) if random_board else None
        g_seed = seed_base * 29 + b * 11
        for rot in range(players):
            rotated = lineup[rot:] + lineup[:rot]
            tasks.append({
                "study": name,
                "board": b,
                "rot": rot,
                "scenario": scenario,
                "players": players,
                "ck": ck,
                "backend": backend,
                "board_seed": b_seed,
                "game_seed": g_seed,
                "lineup": rotated,
            })
    return tasks


def main() -> None:
    t0 = time.perf_counter()
    print("1/2 Running C&K Decision Bank (H=7 rounds x K=8 determinizations with calibrated V_ck)...")
    evaluator = CKValueEvaluator.load("src/catan_engine/models/ck-value-mlp-v1.npz")
    points = mine_ck_points(
        ck_room_builder_full,
        [ck_carbon_cards_only, ck_carbon_play_only],
        boards=28, seed_base=9100000100, max_per_game=7,
    )
    bank_summary = evaluate_policies_on_bank(
        points,
        {
            "ck_room_builder_full": ck_room_builder_full,
            "ck_carbon_cards_only": ck_carbon_cards_only,
            "ck_carbon_play_only": ck_carbon_play_only,
        },
        ck_room_builder_full,
        evaluator,
        determinizations=8,
        horizon_rounds=7,
    )
    print("Decision Bank complete:", json.dumps(bank_summary["contrasts"], indent=2))

    print("2/2 Running Multi-Ecology Full-Game Benchmarks on 6 workers...")
    studies = [
        # C&K 4p Primary 2v2 (600 games = 150 fresh holdout-range boards)
        ("ck4p_2v2_primary", _build_tasks(
            "ck4p_2v2_primary", "base", 4, True,
            ["ck_carbon", "ck_room_builder_full", "ck_carbon", "ck_room_builder_full"],
            boards=150, seed_base=9100001000), "ck_carbon", "ck_room_builder_full"),
        # C&K 4p Play-Only Ablation 2v2 (400 games = 100 fresh boards)
        ("ck4p_2v2_play_only", _build_tasks(
            "ck4p_2v2_play_only", "base", 4, True,
            ["ck_carbon_play_only", "ck_room_builder_full", "ck_carbon_play_only", "ck_room_builder_full"],
            boards=100, seed_base=9100002000), "ck_carbon_play_only", "ck_room_builder_full"),
        # C&K 4p 3v1 Evolutionary Stability / Anti-Crowding & Anti-Free-Riding Gate (400 games)
        ("ck4p_3v1_ess_gate", _build_tasks(
            "ck4p_3v1_ess_gate", "base", 4, True,
            ["ck_carbon", "ck_carbon", "ck_carbon", "ck_room_builder_full"],
            boards=100, seed_base=9100003000), "ck_carbon", "ck_room_builder_full"),
        # C&K 3p Guard (300 games = 100 boards x 3 rotations)
        ("ck3p_guard", _build_tasks(
            "ck3p_guard", "base", 3, True,
            ["ck_carbon", "ck_room_builder_full", "ck_room_builder_full"],
            boards=100, seed_base=9100004000), "ck_carbon", "ck_room_builder_full"),
        # C&K 4p Heterogeneous Archetype Sparring Arena (400 games)
        ("ck4p_sparring_arena", _build_tasks(
            "ck4p_sparring_arena", "base", 4, True,
            ["ck_carbon", "ck_room_builder_full", "ck_metro_rusher", "ck_knight_punisher"],
            boards=100, seed_base=9100005000), "ck_carbon", "ck_room_builder_full"),
        # C&K Search v3 vs Room MCTS v2 (200 games = 50 boards)
        ("ck4p_search_v3_vs_mcts_v2", _build_tasks(
            "ck4p_search_v3_vs_mcts_v2", "base", 4, True,
            ["ck_carbon_search_v3", "ck_room_mcts", "ck_carbon_search_v3", "ck_room_mcts"],
            boards=50, seed_base=9100006000), "ck_carbon_search_v3", "ck_room_mcts"),
        # Combined (Seafarers + C&K) Pooled: New Shores + Fog Islands (400 games)
        ("combined_4p_pooled", (
            _build_tasks("combined_4p_pooled", "new-shores", 4, True,
                         ["combined_carbon", "combined_all_fixes", "combined_carbon", "combined_all_fixes"],
                         boards=50, seed_base=9100007000)
            + [dict(t, board=t["board"] + 50) for t in _build_tasks(
                "combined_4p_pooled", "fog-islands", 4, True,
                ["combined_carbon", "combined_all_fixes", "combined_carbon", "combined_all_fixes"],
                boards=50, seed_base=9100007500)]
        ), "combined_carbon", "combined_all_fixes"),
        # Seafarers 4p Pooled: New Shores + Four Islands + Fog Islands (480 games)
        ("seafarers_4p_pooled", (
            _build_tasks("seafarers_4p_pooled", "new-shores", 4, False,
                         ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                         boards=40, seed_base=9100008000)
            + [dict(t, board=t["board"] + 40) for t in _build_tasks(
                "seafarers_4p_pooled", "four-islands", 4, False,
                ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                boards=40, seed_base=9100008400)]
            + [dict(t, board=t["board"] + 80) for t in _build_tasks(
                "seafarers_4p_pooled", "fog-islands", 4, False,
                ["seafarers_carbon", "seafarers_room_default", "seafarers_carbon", "seafarers_room_default"],
                boards=40, seed_base=9100008800)]
        ), "seafarers_carbon", "seafarers_room_default"),
        # Treasure Islands 4p (Python engine, 160 games = 40 seeds x 4 rotations)
        ("treasure_islands_4p", _build_tasks(
            "treasure_islands_4p", "treasure-islands", 4, False,
            ["ti_carbon", "ti_room_default", "ti_carbon", "ti_room_default"],
            boards=40, seed_base=9100009000, backend="python", random_board=False), "ti_carbon", "ti_room_default"),
        # Base 4p 2v2 (600 games = 150 fresh boards)
        ("base4p_2v2", _build_tasks(
            "base4p_2v2", "base", 4, False,
            ["base_carbon", "port_route_tuned", "base_carbon", "port_route_tuned"],
            boards=150, seed_base=9100010000), "base_carbon", "port_route_tuned"),
        # Base 4p 3v1 ESS Gate (400 games = 100 fresh boards)
        ("base4p_3v1_ess", _build_tasks(
            "base4p_3v1_ess", "base", 4, False,
            ["base_carbon", "base_carbon", "base_carbon", "port_route_tuned"],
            boards=100, seed_base=9100011000), "base_carbon", "port_route_tuned"),
    ]

    all_tasks = [t for _, tasks, _, _ in studies for t in tasks]
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row, task in zip(pool.map(_play_task, all_tasks, chunksize=8), all_tasks):
            by_study[task["study"]].append(row)

    summaries = {}
    for name, _, cand, ref in studies:
        res = _bootstrap_diff(by_study[name], cand, ref)
        summaries[name] = res
        print(f"[{name}] {cand} vs {ref}: h2h={res['h2h_diff_pp']:+.2f}pp {res['h2h_ci95_pp']} | "
              f"excess={res['cand_excess_pp']:+.2f}pp | 3/4:1 trades {res['cand_3or4to1_trades_per_seat']} vs {res['ref_3or4to1_trades_per_seat']}")

    output = {
        "total_games": len(all_tasks),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ck_decision_bank": bank_summary,
        "full_game_studies": summaries,
    }
    out_path = Path("work/carbon_stage3b_3c_benchmarks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Saved complete benchmark results to {out_path} in {output['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
