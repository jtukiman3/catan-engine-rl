"""Reproducible, resumable 3-tier tuning pipeline for Dynamic Objectives (Base & Seafarers, 3p & 4p).

Subcommands:
  check-seeds          Verify zero seed overlap across all internal ranges and experiments/specs/*.json.
  cma-base             Tier-1 CRN CMA-ES + disjoint validation for Base (3p+4p) -> dynamic-base-v1.json.
  cma-seafarers        Tier-1 CRN CMA-ES + disjoint validation for Seafarers (3p+4p) -> dynamic-seafarers-v1.json.
  train-mlp-base       Tier-2 StateValueMLP dataset collection & training -> base-value-mlp-v1.npz.
  train-mlp-seafarers  Tier-2 StateValueMLP dataset collection & training -> seafarers-value-mlp-v1.npz.
  sha-base             Tier-2 MLP alpha sweep + Tier-3 Base search SHA -> dynamic-base-search-v1.json.
  sha-seafarers        Tier-2 MLP alpha sweep + Tier-3 Seafarers search SHA -> dynamic-seafarers-search-v1.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np

TREE = Path(__file__).resolve().parents[2]
SRC_DIR = TREE / "src"
SCRIPTS_DIR = TREE / "scripts" / "training"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from builder_cma import CMAES  # noqa: E402
from catan_engine import experiments, headless, overfit  # noqa: E402
from catan_engine.dynamic_objectives import (  # noqa: E402
    BASE_DYNAMIC_PATH,
    BASE_MLP_PATH,
    BASE_SEARCH_PATH,
    DEFAULT_PRIOR_BASE,
    DEFAULT_PRIOR_SEAFARERS,
    DynamicBasePolicy,
    DynamicBaseSearch,
    DynamicSeafarersBuilder,
    DynamicSeafarersPUCT,
    DynamicSeafarersRollout,
    REGIME_NAMES_BASE,
    REGIME_NAMES_SEAFARERS,
    SEAFARERS_DYNAMIC_PATH,
    SEAFARERS_MLP_PATH,
    SEAFARERS_SEARCH_PATH,
    StateValueMLP,
    ZERO_THETA,
    features_from_view,
    load_base_theta,
    load_seafarers_theta,
)
from catan_engine.smart_setup import SmartSetup  # noqa: E402
from catan_engine.state_value_mlp import fit_state_value_mlp  # noqa: E402

# ---------------------------------------------------------------------------
# Seed Namespace (85000000..86999999)
# ---------------------------------------------------------------------------

SEED_NAMESPACE_MIN = 85_000_000
SEED_NAMESPACE_MAX = 87_000_000  # exclusive
RESERVED_CMA_GENS = 64

OPPONENT_PATHS: dict[str, str] = {
    "base_carbon": "catan_engine.carbon_policies:base_carbon",
    "base_city_dev_rusher": "catan_engine.sparring:base_city_dev_rusher",
    "base_road_port_expander": "catan_engine.sparring:base_road_port_expander",
    "seafarers_carbon": "catan_engine.carbon_policies:seafarers_carbon",
    "seafarers_room_learned_setup": "catan_engine.builder_models:seafarers_room_learned_setup",
    "seafarers_home_city_rusher": "catan_engine.sparring:seafarers_home_city_rusher",
    "seafarers_island_racer": "catan_engine.sparring:seafarers_island_racer",
}

CMA_BASE_TRAIN_PANELS = (
    {"panel": "4p_mirror", "scenario": "base", "players": 4, "base": 85_100_000, "boards": 16,
     "opponents": ("base_carbon", "base_carbon", "base_carbon")},
    {"panel": "4p_mixed", "scenario": "base", "players": 4, "base": 85_110_000, "boards": 12,
     "opponents": ("base_carbon", "base_city_dev_rusher", "base_road_port_expander")},
    {"panel": "3p_mirror", "scenario": "base", "players": 3, "base": 85_120_000, "boards": 16,
     "opponents": ("base_carbon", "base_carbon")},
)

CMA_BASE_VAL_PANELS = (
    {"panel": "4p_mirror", "scenario": "base", "players": 4, "base": 85_150_000, "boards": 35,
     "opponents": ("base_carbon", "base_carbon", "base_carbon")},
    {"panel": "4p_mixed", "scenario": "base", "players": 4, "base": 85_160_000, "boards": 30,
     "opponents": ("base_carbon", "base_city_dev_rusher", "base_road_port_expander")},
    {"panel": "3p_mirror", "scenario": "base", "players": 3, "base": 85_170_000, "boards": 45,
     "opponents": ("base_carbon", "base_carbon")},
)

CMA_SEAFARERS_TRAIN_PANELS = (
    {"panel": "ns_4p_mirror", "scenario": "new-shores", "players": 4, "base": 85_200_000, "boards": 12,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_4p_mixed", "scenario": "new-shores", "players": 4, "base": 85_210_000, "boards": 8,
     "opponents": ("seafarers_room_learned_setup", "seafarers_home_city_rusher", "seafarers_island_racer")},
    {"panel": "fi_4p_mirror", "scenario": "four-islands", "players": 4, "base": 85_220_000, "boards": 8,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_3p_mirror", "scenario": "new-shores", "players": 3, "base": 85_230_000, "boards": 10,
     "opponents": ("seafarers_carbon", "seafarers_carbon")},
)

CMA_SEAFARERS_VAL_PANELS = (
    {"panel": "ns_4p_mirror", "scenario": "new-shores", "players": 4, "base": 85_250_000, "boards": 30,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_4p_mixed", "scenario": "new-shores", "players": 4, "base": 85_260_000, "boards": 25,
     "opponents": ("seafarers_room_learned_setup", "seafarers_home_city_rusher", "seafarers_island_racer")},
    {"panel": "fi_4p_mirror", "scenario": "four-islands", "players": 4, "base": 85_270_000, "boards": 25,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_3p_mirror", "scenario": "new-shores", "players": 3, "base": 85_280_000, "boards": 30,
     "opponents": ("seafarers_carbon", "seafarers_carbon")},
)

MLP_BASE_PANELS = (
    {"panel": "4p", "scenario": "base", "players": 4, "base": 85_300_000, "games": 600},
    {"panel": "3p", "scenario": "base", "players": 3, "base": 85_310_000, "games": 400},
)

MLP_SEAFARERS_PANELS = (
    {"panel": "ns_4p", "scenario": "new-shores", "players": 4, "base": 85_400_000, "games": 350},
    {"panel": "fi_4p", "scenario": "four-islands", "players": 4, "base": 85_410_000, "games": 200},
    {"panel": "fog_4p", "scenario": "fog-islands", "players": 4, "base": 85_420_000, "games": 150},
    {"panel": "ns_3p", "scenario": "new-shores", "players": 3, "base": 85_430_000, "games": 250},
)

# SHA panels use disjoint board-index slices within the dedicated sha-* base seeds.
SHA_BASE_STAGE1_PANELS = (
    {"panel": "4p_s1", "scenario": "base", "players": 4, "base": 86_100_000, "board_start": 0, "boards": 32,
     "opponents": ("base_carbon", "base_carbon", "base_carbon")},
    {"panel": "3p_s1", "scenario": "base", "players": 3, "base": 86_110_000, "board_start": 0, "boards": 24,
     "opponents": ("base_carbon", "base_carbon")},
)  # 128 + 72 = 200 games

SHA_BASE_RUNG1_PANELS = (
    {"panel": "4p_r1", "scenario": "base", "players": 4, "base": 86_100_000, "board_start": 32, "boards": 25,
     "opponents": ("base_carbon", "base_carbon", "base_carbon")},
    {"panel": "3p_r1", "scenario": "base", "players": 3, "base": 86_110_000, "board_start": 24, "boards": 20,
     "opponents": ("base_carbon", "base_carbon")},
)  # 100 + 60 = 160 games

SHA_BASE_RUNG2_PANELS = (
    {"panel": "4p_r2", "scenario": "base", "players": 4, "base": 86_100_000, "board_start": 57, "boards": 57,
     "opponents": ("base_carbon", "base_carbon", "base_carbon")},
    {"panel": "3p_r2", "scenario": "base", "players": 3, "base": 86_110_000, "board_start": 44, "boards": 44,
     "opponents": ("base_carbon", "base_carbon")},
)  # 228 + 132 = 360 games

SHA_SEAFARERS_STAGE1_PANELS = (
    {"panel": "ns_4p_s1", "scenario": "new-shores", "players": 4, "base": 86_200_000, "board_start": 0, "boards": 25,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "fog_4p_s1", "scenario": "fog-islands", "players": 4, "base": 86_210_000, "board_start": 0, "boards": 10,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_3p_s1", "scenario": "new-shores", "players": 3, "base": 86_220_000, "board_start": 0, "boards": 20,
     "opponents": ("seafarers_carbon", "seafarers_carbon")},
)  # 100 + 40 + 60 = 200 games

SHA_SEAFARERS_RUNG1_PANELS = (
    {"panel": "ns_4p_r1", "scenario": "new-shores", "players": 4, "base": 86_200_000, "board_start": 25, "boards": 18,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_3p_r1", "scenario": "new-shores", "players": 3, "base": 86_220_000, "board_start": 20, "boards": 16,
     "opponents": ("seafarers_carbon", "seafarers_carbon")},
)  # 72 + 48 = 120 games

SHA_SEAFARERS_RUNG2_PANELS = (
    {"panel": "ns_4p_r2", "scenario": "new-shores", "players": 4, "base": 86_200_000, "board_start": 43, "boards": 24,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "fog_4p_r2", "scenario": "fog-islands", "players": 4, "base": 86_210_000, "board_start": 10, "boards": 18,
     "opponents": ("seafarers_carbon", "seafarers_carbon", "seafarers_carbon")},
    {"panel": "ns_3p_r2", "scenario": "new-shores", "players": 3, "base": 86_220_000, "board_start": 36, "boards": 24,
     "opponents": ("seafarers_carbon", "seafarers_carbon")},
)  # 96 + 72 + 72 = 240 games


# ---------------------------------------------------------------------------
# Seed Derivation & Disjointness Verification
# ---------------------------------------------------------------------------

def derive_panel_tasks(
    panels: tuple[dict[str, Any], ...],
    *,
    gen_offset: int = 0,
    expand_seats: bool = True,
) -> list[dict[str, Any]]:
    """Expand panel specs into concrete game tasks using experiments._derive."""
    tasks: list[dict[str, Any]] = []
    for p in panels:
        base = int(p["base"]) + int(gen_offset)
        scenario = str(p["scenario"])
        players = int(p["players"])
        board_start = int(p.get("board_start", 0))
        count = int(p.get("boards", p.get("games", 0)))
        opponents = list(p.get("opponents", ()))
        used_b: set[int] = set()
        used_d: set[int] = set()
        # Advance collision-avoidance sets consistently from 0..board_start+count-1
        for i in range(board_start + count):
            board_seed = experiments._derive(base, f"board|{i}", used_b)
            game_seed = experiments._derive(base, f"dice|{i}|0", used_d)
            if i < board_start:
                continue
            if expand_seats:
                for seat in range(players):
                    tasks.append({
                        "panel": p["panel"],
                        "scenario": scenario,
                        "players": players,
                        "board": i,
                        "board_seed": board_seed,
                        "seed": game_seed,
                        "seat": seat,
                        "opponents": opponents,
                    })
            else:
                tasks.append({
                    "panel": p["panel"],
                    "scenario": scenario,
                    "players": players,
                    "board": i,
                    "board_seed": board_seed,
                    "seed": game_seed,
                })
    return tasks


def _task_seed_set(tasks: list[dict[str, Any]]) -> set[int]:
    out: set[int] = set()
    for t in tasks:
        out.add(int(t["seed"]))
        if t.get("board_seed") is not None:
            out.add(int(t["board_seed"]))
    return out


def _entry_derived_seeds(entry: dict[str, Any]) -> set[int]:
    base = int(entry["seed"])
    count = int(entry["count"])
    dice = int(entry.get("dice_per_board", 1))
    mode = entry.get("mode", "random")
    used_b: set[int] = set()
    used_d: set[int] = set()
    seeds: set[int] = set()
    if mode == "random":
        for i in range(count):
            seeds.add(experiments._derive(base, f"board|{i}", used_b))
    for i in range(count):
        for d in range(dice):
            seeds.add(experiments._derive(base, f"dice|{i}|{d}", used_d))
    return seeds


def check_seeds(max_generations: int = RESERVED_CMA_GENS) -> dict[str, Any]:
    """Verify zero overlap across all internal seed ranges and experiments/specs/*.json."""
    internal_bases: dict[str, set[int]] = {}
    internal_derived: dict[str, set[int]] = {}

    # 1. CMA-Base train & val
    cb_train_bases, cb_train_derived = set(), set()
    for g in range(max_generations):
        for p in CMA_BASE_TRAIN_PANELS:
            cb_train_bases.add(p["base"] + g)
        cb_train_derived |= _task_seed_set(derive_panel_tasks(CMA_BASE_TRAIN_PANELS, gen_offset=g))
    internal_bases["cma-base:train"] = cb_train_bases
    internal_derived["cma-base:train"] = cb_train_derived

    internal_bases["cma-base:val"] = {p["base"] for p in CMA_BASE_VAL_PANELS}
    internal_derived["cma-base:val"] = _task_seed_set(derive_panel_tasks(CMA_BASE_VAL_PANELS))

    # 2. CMA-Seafarers train & val
    cs_train_bases, cs_train_derived = set(), set()
    for g in range(max_generations):
        for p in CMA_SEAFARERS_TRAIN_PANELS:
            cs_train_bases.add(p["base"] + g)
        cs_train_derived |= _task_seed_set(derive_panel_tasks(CMA_SEAFARERS_TRAIN_PANELS, gen_offset=g))
    internal_bases["cma-seafarers:train"] = cs_train_bases
    internal_derived["cma-seafarers:train"] = cs_train_derived

    internal_bases["cma-seafarers:val"] = {p["base"] for p in CMA_SEAFARERS_VAL_PANELS}
    internal_derived["cma-seafarers:val"] = _task_seed_set(derive_panel_tasks(CMA_SEAFARERS_VAL_PANELS))

    # 3. MLP collection
    internal_bases["train-mlp-base"] = {p["base"] for p in MLP_BASE_PANELS}
    internal_derived["train-mlp-base"] = _task_seed_set(derive_panel_tasks(MLP_BASE_PANELS, expand_seats=False))

    internal_bases["train-mlp-seafarers"] = {p["base"] for p in MLP_SEAFARERS_PANELS}
    internal_derived["train-mlp-seafarers"] = _task_seed_set(
        derive_panel_tasks(MLP_SEAFARERS_PANELS, expand_seats=False)
    )

    # 4. SHA (stage1, rung1, rung2 share base seeds by disjoint board_start slices; check derived disjointness!)
    internal_bases["sha-base"] = {p["base"] for p in SHA_BASE_STAGE1_PANELS}
    internal_derived["sha-base:stage1"] = _task_seed_set(derive_panel_tasks(SHA_BASE_STAGE1_PANELS))
    internal_derived["sha-base:rung1"] = _task_seed_set(derive_panel_tasks(SHA_BASE_RUNG1_PANELS))
    internal_derived["sha-base:rung2"] = _task_seed_set(derive_panel_tasks(SHA_BASE_RUNG2_PANELS))

    internal_bases["sha-seafarers"] = {p["base"] for p in SHA_SEAFARERS_STAGE1_PANELS}
    internal_derived["sha-seafarers:stage1"] = _task_seed_set(derive_panel_tasks(SHA_SEAFARERS_STAGE1_PANELS))
    internal_derived["sha-seafarers:rung1"] = _task_seed_set(derive_panel_tasks(SHA_SEAFARERS_RUNG1_PANELS))
    internal_derived["sha-seafarers:rung2"] = _task_seed_set(derive_panel_tasks(SHA_SEAFARERS_RUNG2_PANELS))

    # Verify all internal base seeds stay strictly inside [85000000, 87000000)
    for bucket, bases in internal_bases.items():
        for b in bases:
            if not (SEED_NAMESPACE_MIN <= b < SEED_NAMESPACE_MAX):
                raise AssertionError(f"base seed {b} in {bucket} outside [{SEED_NAMESPACE_MIN}, {SEED_NAMESPACE_MAX})")

    # Verify pairwise disjointness of internal base buckets
    base_names = list(internal_bases)
    for i, a in enumerate(base_names):
        for b in base_names[i + 1:]:
            ov = internal_bases[a] & internal_bases[b]
            if ov:
                raise AssertionError(f"internal base seed overlap between {a} and {b}: {sorted(ov)[:5]}")

    # Verify pairwise disjointness of all internal derived seed buckets
    derived_names = list(internal_derived)
    for i, a in enumerate(derived_names):
        for b in derived_names[i + 1:]:
            ov = internal_derived[a] & internal_derived[b]
            if ov:
                raise AssertionError(f"internal derived seed overlap between {a} and {b}: {sorted(ov)[:5]}")

    # Verify zero overlap with all experiments/specs/*.json (and all overfit.collect() entries)
    entries = overfit.collect()
    spec_entries = [e for e in entries if e.get("source") == "spec"]
    all_internal_bases = set().union(*internal_bases.values())
    all_internal_derived = set().union(*internal_derived.values())

    for e in entries:
        ebase = int(e["seed"])
        if ebase in all_internal_bases:
            raise AssertionError(
                f"base seed {ebase} overlaps with {e.get('source')}:{e.get('name')} ({e.get('path')})"
            )
        ederived = _entry_derived_seeds(e)
        ov = all_internal_derived & ederived
        if ov:
            raise AssertionError(
                f"derived seed overlap with {e.get('source')}:{e.get('name')} ({e.get('path')}): {sorted(ov)[:5]}"
            )

    return {
        "status": "ok",
        "namespace": [SEED_NAMESPACE_MIN, SEED_NAMESPACE_MAX - 1],
        "reserved_cma_generations": max_generations,
        "internal_derived_counts": {k: len(v) for k, v in internal_derived.items()},
        "overfit_entries_checked": len(entries),
        "spec_files_checked": len(spec_entries),
    }


# ---------------------------------------------------------------------------
# Common Utilities: Fitness, Caching, Policy Construction, Execution
# ---------------------------------------------------------------------------

def clip_theta(x: Any) -> tuple[float, ...]:
    return tuple(round(float(max(-2.0, min(2.0, v))), 6) for v in x)


def shaped_fitness(won: bool, players: int, my_vp: float, max_rival_vp: float) -> float:
    base = (1.0 if won else 0.0) - 1.0 / players
    vp_term = 0.025 * max(-1.0, min(1.5, (my_vp - max_rival_vp) / 4.0))
    blowout_pen = 0.02 if (not won and (max_rival_vp - my_vp) >= 5.0) else 0.0
    return base + vp_term - blowout_pen


def pure_win_excess(won: bool, players: int) -> float:
    return (1.0 if won else 0.0) - 1.0 / players


def _job_id(task: dict[str, Any], cand_spec: dict[str, Any]) -> str:
    payload = {"task": task, "cand": cand_spec}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def _resolve_opponent(name: str, seed: int):
    path = OPPONENT_PATHS.get(name, name)
    return headless.resolve_policy(path)(seed)


def _load_mlp_cached(mode: str) -> StateValueMLP | None:
    path = BASE_MLP_PATH if mode == "base" else SEAFARERS_MLP_PATH
    if not path.exists():
        return None
    return StateValueMLP.load(path)


def _make_focal_agent(cand_spec: dict[str, Any], seat_seed: int, scenario: str):
    """Instantiate focal agent from a JSON-serializable candidate spec."""
    kind = cand_spec["kind"]
    if kind == "base_dynamic":
        theta = tuple(float(x) for x in cand_spec["theta"])
        alpha = float(cand_spec.get("mlp_alpha", 0.0))
        mlp = _load_mlp_cached("base") if alpha != 0.0 else None
        return DynamicBasePolicy(seat_seed, theta=theta, mlp_eval=mlp, mlp_alpha=alpha if mlp is not None else 0.0)

    if kind == "base_search":
        theta = tuple(float(x) for x in cand_spec["theta"])
        alpha = float(cand_spec.get("mlp_alpha", 0.0))
        mlp = _load_mlp_cached("base") if alpha != 0.0 else None
        pol = DynamicBasePolicy(seat_seed, theta=theta, mlp_eval=mlp, mlp_alpha=alpha if mlp is not None else 0.0)
        return DynamicBaseSearch(
            pol,
            beam_width=int(cand_spec.get("beam_width", 8)),
            max_depth=int(cand_spec.get("max_depth", 4)),
            margin=float(cand_spec.get("margin", 0.15)),
        )

    if kind == "seafarers_dynamic":
        theta = tuple(float(x) for x in cand_spec["theta"])
        alpha = float(cand_spec.get("mlp_alpha", 0.0))
        mlp = _load_mlp_cached("seafarers") if alpha != 0.0 else None
        body = DynamicSeafarersBuilder(
            seat_seed,
            theta=theta,
            scenario=scenario,
            mlp_eval=mlp,
            mlp_alpha=alpha if mlp is not None else 0.0,
        )
        return SmartSetup(body, seat_seed, "seafarers-builder-random", mode="seafarers")

    if kind == "seafarers_puct":
        theta = tuple(float(x) for x in cand_spec["theta"])
        alpha = float(cand_spec.get("mlp_alpha", 0.0))
        mlp = _load_mlp_cached("seafarers") if alpha != 0.0 else None
        search = DynamicSeafarersPUCT(
            seat_seed,
            theta=theta,
            scenario=scenario,
            iterations=int(cand_spec.get("iterations", 32)),
            depth=int(cand_spec.get("depth", 4)),
            c_puct=float(cand_spec.get("c_puct", 0.28)),
            mlp_eval=mlp,
            mlp_alpha=alpha if mlp is not None else 0.0,
        )
        # Attach lightweight overturn counter on _search without modifying library code.
        search._sha_stats = {"decisions": 0, "overturned": 0}
        orig_search = search._search

        def _tracked_search(obs, root, baseline, delegate):
            chosen = orig_search(obs, root, baseline, delegate)
            search._sha_stats["decisions"] += 1
            if chosen != baseline:
                search._sha_stats["overturned"] += 1
            return chosen

        search._search = _tracked_search
        return SmartSetup(search, seat_seed, "seafarers-builder-random", mode="seafarers")

    if kind == "seafarers_rollout":
        theta = tuple(float(x) for x in cand_spec["theta"])
        alpha = float(cand_spec.get("mlp_alpha", 0.0))
        mlp = _load_mlp_cached("seafarers") if alpha != 0.0 else None
        search = DynamicSeafarersRollout(
            seat_seed,
            theta=theta,
            scenario=scenario,
            top_k=int(cand_spec.get("top_k", 4)),
            determinizations=int(cand_spec.get("determinizations", 4)),
            horizon=int(cand_spec.get("horizon", 2)),
            margin=float(cand_spec.get("margin", 0.3)),
            time_budget_s=float(cand_spec.get("time_budget_s", 1.2)),
            mlp_eval=mlp,
            mlp_alpha=alpha if mlp is not None else 0.0,
        )
        return SmartSetup(search, seat_seed, "seafarers-builder-random", mode="seafarers")

    raise ValueError(f"unknown candidate kind: {kind!r}")


def _extract_search_stats(agent: Any) -> tuple[int, int]:
    """Return (decisions, overturned) for a Tier-3 search agent (or 0, 0 for non-search)."""
    inner = agent.policy if isinstance(agent, SmartSetup) else agent
    if hasattr(inner, "_sha_stats"):
        st = inner._sha_stats
        return int(st.get("decisions", 0)), int(st.get("overturned", 0))
    st = getattr(inner, "stats", None)
    if isinstance(st, dict):
        dec = int(st.get("decisions", 0))
        ov = int(st.get("overturned", st.get("changed", 0)))
        return dec, ov
    return 0, 0


def _play_eval_job(job: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    """Play one evaluation game on the Rust backend with domestic_trade=False."""
    task, cand_spec, track_timing = job
    players = int(task["players"])
    focal = int(task["seat"])
    seed = int(task["seed"])
    scenario = str(task["scenario"])
    board_seed = task["board_seed"]
    opponents = list(task["opponents"])
    started = time.perf_counter()
    action_times_ms: list[float] = []
    search_decisions = 0
    search_overturned = 0

    try:
        env = headless.make_env(
            scenario,
            players,
            domestic_trade=False,
            max_steps=5000,
            turn_rule="paired",
            backend="rust",
            board_seed=board_seed,
        )
        obs = env.reset(seed=seed)
        agents: list[Any] = [None] * players
        agents[focal] = _make_focal_agent(cand_spec, seed * 1009 + focal, scenario)
        for k, opp_name in enumerate(opponents):
            s = (focal + 1 + k) % players
            agents[s] = _resolve_opponent(opp_name, seed * 1009 + s)

        while env.actor is not None:
            actor = env.actor
            if track_timing and actor == focal and obs["view"]["phase"] == "action":
                t0 = time.perf_counter()
                act = agents[actor].choose_action(obs)
                action_times_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                act = agents[actor].choose_action(obs)
            obs = env.step(actor, act)["observation"]

        if env.failed is not None:
            raise RuntimeError(f"env failed: {env.failed}")
        game = env.game
        outcome = "completed" if env.terminated else "truncated"
        winner = game.winner
        turns = game.turn
        scores = list(game.native.scores(True)) if hasattr(game, "native") else [
            game._score(i, reveal_vp=True) for i in range(players)
        ]
        error = None
        if track_timing:
            search_decisions, search_overturned = _extract_search_stats(agents[focal])
    except Exception as exc:
        outcome, winner, scores, turns = "error", None, None, None
        error = f"{type(exc).__name__}: {exc}"[:300]

    won = outcome == "completed" and winner == focal
    if scores is not None:
        my_vp = float(scores[focal])
        max_rival_vp = float(max(scores[i] for i in range(players) if i != focal))
    else:
        my_vp, max_rival_vp = 0.0, 10.0

    row: dict[str, Any] = {
        "job": _job_id(task, cand_spec),
        "panel": task["panel"],
        "scenario": scenario,
        "players": players,
        "board": task["board"],
        "board_seed": board_seed,
        "seed": seed,
        "seat": focal,
        "outcome": outcome,
        "won": won,
        "winner": winner,
        "scores": scores,
        "turns": turns,
        "fitness": round(shaped_fitness(won, players, my_vp, max_rival_vp), 6),
        "win_excess": round(pure_win_excess(won, players), 6),
        "error": error,
        "seconds": round(time.perf_counter() - started, 3),
    }
    if track_timing:
        if action_times_ms:
            ordered = sorted(action_times_ms)
            p50 = ordered[len(ordered) // 2]
            p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
            row["decision_ms_p50"] = round(p50, 3)
            row["decision_ms_p95"] = round(p95, 3)
            row["action_decisions"] = len(ordered)
        else:
            row["decision_ms_p50"] = None
            row["decision_ms_p95"] = None
            row["action_decisions"] = 0
        row["search_decisions"] = search_decisions
        row["search_overturned"] = search_overturned
    return row


def run_eval_jobs(
    jobs: list[tuple[dict[str, Any], dict[str, Any], bool]],
    workers: int,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Run evaluation jobs in parallel with content-addressed JSONL resumable caching."""
    ids = [_job_id(t, c) for t, c, _ in jobs]
    done: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done[row["job"]] = row
            except (json.JSONDecodeError, KeyError):
                continue

    todo: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    queued: set[str] = set()
    for job, key in zip(jobs, ids):
        if key not in done and key not in queued:
            queued.add(key)
            todo.append(job)

    if todo:
        os.environ["PYTHONHASHSEED"] = "0"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a") as sink:
            if workers <= 1:
                for row in map(_play_eval_job, todo):
                    done[row["job"]] = row
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
            else:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    for row in pool.map(_play_eval_job, todo, chunksize=4):
                        done[row["job"]] = row
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
    return [done[k] for k in ids]


def _summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    errors = sum(1 for r in rows if r["outcome"] == "error")
    completed = sum(1 for r in rows if r["outcome"] == "completed")
    wins = sum(1 for r in rows if r["won"])
    mean_excess = statistics.fmean(r["win_excess"] for r in rows) if n else 0.0
    mean_fit = statistics.fmean(r["fitness"] for r in rows) if n else 0.0
    by_panel: dict[str, dict[str, Any]] = {}
    for pname in sorted({r["panel"] for r in rows}):
        sub = [r for r in rows if r["panel"] == pname]
        by_panel[pname] = {
            "games": len(sub),
            "wins": sum(1 for r in sub if r["won"]),
            "win_rate": round(sum(1 for r in sub if r["won"]) / max(1, len(sub)), 4),
            "win_excess": round(statistics.fmean(r["win_excess"] for r in sub), 4),
        }
    out: dict[str, Any] = {
        "games": n,
        "completed": completed,
        "errors": errors,
        "wins": wins,
        "win_rate": round(wins / max(1, n), 4),
        "win_excess": round(mean_excess, 5),
        "shaped_fitness": round(mean_fit, 5),
        "by_panel": by_panel,
    }
    p50s = [r["decision_ms_p50"] for r in rows if r.get("decision_ms_p50") is not None]
    p95s = [r["decision_ms_p95"] for r in rows if r.get("decision_ms_p95") is not None]
    if p50s:
        out["decision_ms_median"] = round(statistics.median(p50s), 3)
        out["decision_ms_p95"] = round(statistics.median(p95s), 3)
        tot_sdec = sum(int(r.get("search_decisions", 0)) for r in rows)
        tot_sov = sum(int(r.get("search_overturned", 0)) for r in rows)
        out["search_decisions"] = tot_sdec
        out["search_overturned"] = tot_sov
        out["overturn_rate"] = round(tot_sov / tot_sdec, 4) if tot_sdec else 0.0
    return out


# ---------------------------------------------------------------------------
# Tier 1: CRN CMA-ES + Disjoint Validation (cma-base / cma-seafarers)
# ---------------------------------------------------------------------------

def _is_distinct_theta(cand: tuple[float, ...], existing: list[tuple[float, ...]], min_l2: float = 0.08) -> bool:
    arr = np.asarray(cand, dtype=float)
    for other in existing:
        if float(np.linalg.norm(arr - np.asarray(other, dtype=float))) < min_l2:
            return False
    return True


def run_cma(
    mode: str,
    *,
    generations: int,
    workers: int,
    out_dir: Path,
    sigma0: float = 0.45,
    lam: int = 10,
) -> dict[str, Any]:
    assert mode in ("base", "seafarers")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_panels = CMA_BASE_TRAIN_PANELS if mode == "base" else CMA_SEAFARERS_TRAIN_PANELS
    val_panels = CMA_BASE_VAL_PANELS if mode == "base" else CMA_SEAFARERS_VAL_PANELS
    prior_theta = DEFAULT_PRIOR_BASE if mode == "base" else DEFAULT_PRIOR_SEAFARERS
    regime_names = REGIME_NAMES_BASE if mode == "base" else REGIME_NAMES_SEAFARERS
    cand_kind = "base_dynamic" if mode == "base" else "seafarers_dynamic"
    freeze_path = BASE_DYNAMIC_PATH if mode == "base" else SEAFARERS_DYNAMIC_PATH
    cma_seed = 85_000_001 if mode == "base" else 85_000_002

    state_path = out_dir / f"{mode}_cma_state.json"
    hist_path = out_dir / f"{mode}_cma_history.jsonl"
    cache_path = out_dir / f"{mode}_cma_games.jsonl"

    if state_path.exists():
        saved = json.loads(state_path.read_text())
        es = CMAES.from_state(saved["es"])
        train_archive: list[dict[str, Any]] = saved.get("train_archive", [])
        print(f"[cma-{mode}] Resuming from generation {es.generation}/{generations}", flush=True)
    else:
        es = CMAES(mean=np.zeros(6, dtype=float), sigma=sigma0, lam=lam, seed=cma_seed)
        train_archive = []

    while es.generation < generations:
        g = es.generation
        t0 = time.perf_counter()
        inject = [ZERO_THETA, prior_theta] if g == 0 else ()
        raw_points = es.ask(inject=inject)
        clipped_points = [clip_theta(pt) for pt in raw_points]
        center_theta = clip_theta(es.mean)

        tasks = derive_panel_tasks(train_panels, gen_offset=g)
        jobs: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
        # Evaluate all lambda population points + non-updating center probe
        all_thetas = clipped_points + [center_theta]
        for th in all_thetas:
            spec = {"kind": cand_kind, "theta": list(th), "mlp_alpha": 0.0}
            for task in tasks:
                jobs.append((task, spec, False))

        rows = run_eval_jobs(jobs, workers=workers, cache_path=cache_path)
        per_cand = len(tasks)
        pop_fitness: list[float] = []
        pop_excess: list[float] = []
        for idx, th in enumerate(clipped_points):
            sub = rows[idx * per_cand : (idx + 1) * per_cand]
            s = _summarize_eval_rows(sub)
            pop_fitness.append(s["shaped_fitness"])
            pop_excess.append(s["win_excess"])
            train_archive.append({
                "gen": g,
                "theta": list(th),
                "shaped_fitness": s["shaped_fitness"],
                "win_excess": s["win_excess"],
                "win_rate": s["win_rate"],
            })

        center_rows = rows[len(clipped_points) * per_cand :]
        center_summary = _summarize_eval_rows(center_rows)

        es.tell(raw_points, pop_fitness)
        best_i = int(np.argmax(pop_fitness))
        rec = {
            "gen": g,
            "sigma": round(es.sigma, 5),
            "games_per_cand": per_cand,
            "center_theta": list(center_theta),
            "center_fitness": center_summary["shaped_fitness"],
            "center_win_excess": center_summary["win_excess"],
            "best_theta": list(clipped_points[best_i]),
            "best_fitness": pop_fitness[best_i],
            "best_win_excess": pop_excess[best_i],
            "mean_pop_fitness": round(statistics.fmean(pop_fitness), 5),
            "pop_fitness": pop_fitness,
            "pop_win_excess": pop_excess,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        with hist_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

        # Keep archive sorted & bounded for state persistence
        train_archive.sort(key=lambda r: (r["shaped_fitness"], r["win_excess"]), reverse=True)
        state_path.write_text(json.dumps({
            "mode": mode,
            "generations_target": generations,
            "es": es.state(),
            "train_archive": train_archive[:60],
        }, indent=2))
        print(
            f"[cma-{mode}] gen={g} best_fit={rec['best_fitness']:+.4f} best_exc={rec['best_win_excess']:+.4f} "
            f"center_exc={rec['center_win_excess']:+.4f} sigma={es.sigma:.3f} ({rec['wall_seconds']}s)",
            flush=True,
        )

    # Disjoint validation comparing zeros, prior, final center, and top-3 distinct training candidates
    final_center = clip_theta(es.mean)
    val_candidates: list[tuple[str, tuple[float, ...]]] = [
        ("zeros", clip_theta(ZERO_THETA)),
        ("prior", clip_theta(prior_theta)),
        ("center", final_center),
    ]
    seen_thetas = [th for _, th in val_candidates]
    top_k_added = 0
    for item in train_archive:
        th = clip_theta(item["theta"])
        if _is_distinct_theta(th, seen_thetas):
            top_k_added += 1
            val_candidates.append((f"train_top{top_k_added}_g{item['gen']}", th))
            seen_thetas.append(th)
            if top_k_added >= 3:
                break

    val_tasks = derive_panel_tasks(val_panels)
    val_jobs: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    for _, th in val_candidates:
        spec = {"kind": cand_kind, "theta": list(th), "mlp_alpha": 0.0}
        for task in val_tasks:
            val_jobs.append((task, spec, False))

    print(
        f"[cma-{mode}] Running disjoint validation: {len(val_candidates)} candidates x {len(val_tasks)} games",
        flush=True,
    )
    val_rows = run_eval_jobs(val_jobs, workers=workers, cache_path=cache_path)
    n_val = len(val_tasks)
    val_summary: dict[str, Any] = {}
    for idx, (label, th) in enumerate(val_candidates):
        sub = val_rows[idx * n_val : (idx + 1) * n_val]
        s = _summarize_eval_rows(sub)
        s["theta"] = list(th)
        val_summary[label] = s
        print(
            f"[cma-{mode}] val {label:16s} exc={s['win_excess']:+.4f} wr={s['win_rate']:.4f} "
            f"games={s['games']} errs={s['errors']}",
            flush=True,
        )

    # Select strictly by unshaped pure win-rate excess (tie-break: win_rate, then smaller L2 norm)
    winner_label = max(
        val_summary,
        key=lambda lbl: (
            val_summary[lbl]["win_excess"],
            val_summary[lbl]["win_rate"],
            -float(np.linalg.norm(val_summary[lbl]["theta"])),
        ),
    )
    zeros_exc = float(val_summary["zeros"]["win_excess"])
    winner_exc = float(val_summary[winner_label]["win_excess"])
    frozen = {
        "mode": mode,
        "winner_label": winner_label,
        "theta": val_summary[winner_label]["theta"],
        "regime_names": list(regime_names),
        "zeros_val_excess": round(zeros_exc, 5),
        "winner_val_excess": round(winner_exc, 5),
        "margin_vs_zeros": round(winner_exc - zeros_exc, 5),
        "validation_summary": val_summary,
    }
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")
    print(
        f"[cma-{mode}] Froze winner={winner_label} exc={winner_exc:+.4f} "
        f"(vs zeros {zeros_exc:+.4f}, margin {winner_exc - zeros_exc:+.4f}) -> {freeze_path}",
        flush=True,
    )
    return frozen


# ---------------------------------------------------------------------------
# Tier 2: StateValueMLP Dataset Collection & Training
# ---------------------------------------------------------------------------

def _mlp_lineup(mode: str, players: int, board_idx: int) -> list[str]:
    if mode == "base":
        if players == 4:
            pools = (
                ["base_dynamic", "base_carbon", "base_city_dev_rusher", "base_road_port_expander"],
                ["base_dynamic", "base_dynamic", "base_city_dev_rusher", "base_road_port_expander"],
                ["base_dynamic", "base_carbon", "base_carbon", "base_city_dev_rusher"],
                ["base_dynamic", "base_carbon", "base_carbon", "base_road_port_expander"],
            )
        else:
            pools = (
                ["base_dynamic", "base_carbon", "base_city_dev_rusher"],
                ["base_dynamic", "base_carbon", "base_road_port_expander"],
                ["base_dynamic", "base_city_dev_rusher", "base_road_port_expander"],
            )
    else:
        if players == 4:
            pools = (
                ["seafarers_dynamic", "seafarers_carbon", "seafarers_home_city_rusher", "seafarers_island_racer"],
                ["seafarers_dynamic", "seafarers_room_learned_setup", "seafarers_home_city_rusher", "seafarers_island_racer"],
                ["seafarers_dynamic", "seafarers_carbon", "seafarers_carbon", "seafarers_island_racer"],
                ["seafarers_dynamic", "seafarers_carbon", "seafarers_room_learned_setup", "seafarers_home_city_rusher"],
            )
        else:
            pools = (
                ["seafarers_dynamic", "seafarers_carbon", "seafarers_home_city_rusher"],
                ["seafarers_dynamic", "seafarers_carbon", "seafarers_island_racer"],
                ["seafarers_dynamic", "seafarers_room_learned_setup", "seafarers_island_racer"],
            )
    base_lineup = pools[board_idx % len(pools)]
    rot = board_idx % players
    return [base_lineup[(s - rot) % players] for s in range(players)]


def _make_mlp_agent(name: str, seed: int, scenario: str):
    if name == "base_dynamic":
        return DynamicBasePolicy(seed, theta=load_base_theta())
    if name == "seafarers_dynamic":
        body = DynamicSeafarersBuilder(seed, theta=load_seafarers_theta(), scenario=scenario)
        return SmartSetup(body, seed, "seafarers-builder-random", mode="seafarers")
    return _resolve_opponent(name, seed)


def _collect_mlp_game(job: tuple[str, dict[str, Any], int]) -> dict[str, Any]:
    """Play one mixed-archetype game and sample ~14 action-phase feature snapshots."""
    mode, task, target_samples = job
    scenario = str(task["scenario"])
    players = int(task["players"])
    board_seed = task["board_seed"]
    seed = int(task["seed"])
    lineup = _mlp_lineup(mode, players, int(task["board"]))
    group = f"{scenario}:{board_seed}"

    try:
        env = headless.make_env(
            scenario,
            players,
            domestic_trade=False,
            max_steps=5000,
            turn_rule="paired",
            backend="rust",
            board_seed=board_seed,
        )
        obs = env.reset(seed=seed)
        agents = [_make_mlp_agent(lineup[s], seed * 1009 + s, scenario) for s in range(players)]

        raw_snaps: list[tuple[int, np.ndarray]] = []
        last_turn_actor: tuple[int, int] | None = None
        while env.actor is not None:
            actor = env.actor
            view = obs["view"]
            if view["phase"] == "action" and view.get("current_player") == actor:
                key = (int(view.get("turn", 0)), int(actor))
                if key != last_turn_actor:
                    last_turn_actor = key
                    raw_snaps.append((actor, features_from_view(obs)))
            obs = env.step(actor, agents[actor].choose_action(obs))["observation"]

        if env.failed is not None or not env.terminated or env.game.winner is None:
            return {"ok": False, "group": group, "X": [], "y": []}

        winner = int(env.game.winner)
        if len(raw_snaps) > target_samples:
            # Uniformly stratified subsample across game progression
            rng = random.Random(seed ^ 0x5A5A)
            indices = sorted(rng.sample(range(len(raw_snaps)), target_samples))
            chosen = [raw_snaps[i] for i in indices]
        else:
            chosen = raw_snaps

        X_rows = [feat.astype(np.float32).tolist() for _, feat in chosen]
        y_rows = [1.0 if seat == winner else 0.0 for seat, _ in chosen]
        return {"ok": True, "group": group, "X": X_rows, "y": y_rows}
    except Exception:
        return {"ok": False, "group": group, "X": [], "y": []}


def run_train_mlp(
    mode: str,
    *,
    workers: int,
    out_dir: Path,
    samples_per_game: int = 14,
) -> dict[str, Any]:
    assert mode in ("base", "seafarers")
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = MLP_BASE_PANELS if mode == "base" else MLP_SEAFARERS_PANELS
    model_path = BASE_MLP_PATH if mode == "base" else SEAFARERS_MLP_PATH
    metrics_path = out_dir / f"{mode}_mlp_metrics.json"
    dataset_path = out_dir / f"{mode}_mlp_dataset.npz"
    fit_seed = 85_300_001 if mode == "base" else 85_400_001

    tasks = derive_panel_tasks(panels, expand_seats=False)
    t0 = time.perf_counter()

    if dataset_path.exists():
        print(f"[train-mlp-{mode}] Reusing cached dataset {dataset_path}", flush=True)
        with np.load(dataset_path, allow_pickle=False) as d:
            X = d["X"]
            y = d["y"]
            groups = d["groups"]
            games_completed = int(d["games_completed"].item())
    else:
        jobs = [(mode, task, samples_per_game) for task in tasks]
        print(f"[train-mlp-{mode}] Collecting snapshots from {len(jobs)} games (workers={workers})", flush=True)
        os.environ["PYTHONHASHSEED"] = "0"
        X_list: list[list[float]] = []
        y_list: list[float] = []
        g_list: list[str] = []
        games_completed = 0
        if workers <= 1:
            results = map(_collect_mlp_game, jobs)
            for res in results:
                if res["ok"] and res["X"]:
                    games_completed += 1
                    X_list.extend(res["X"])
                    y_list.extend(res["y"])
                    g_list.extend([res["group"]] * len(res["y"]))
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for res in pool.map(_collect_mlp_game, jobs, chunksize=4):
                    if res["ok"] and res["X"]:
                        games_completed += 1
                        X_list.extend(res["X"])
                        y_list.extend(res["y"])
                        g_list.extend([res["group"]] * len(res["y"]))

        if not X_list:
            raise RuntimeError(f"no completed games collected for train-mlp-{mode}")
        X = np.asarray(X_list, dtype=np.float32)
        y = np.asarray(y_list, dtype=np.float32)
        groups = np.asarray(g_list)
        np.savez(dataset_path, X=X, y=y, groups=groups, games_completed=np.array(games_completed))

    collect_s = round(time.perf_counter() - t0, 2)
    print(
        f"[train-mlp-{mode}] Fitting StateValueMLP on {len(y)} snapshots from {games_completed}/{len(tasks)} games",
        flush=True,
    )
    model, metrics = fit_state_value_mlp(X, y, groups, seed=fit_seed)
    model.save(model_path)

    report = {
        "mode": mode,
        "model_path": str(model_path),
        "games_total": len(tasks),
        "games_completed": games_completed,
        "total_snapshots": int(len(y)),
        "snapshots_per_game": round(len(y) / max(1, games_completed), 2),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "collect_seconds": collect_s,
        "metrics": metrics,
    }
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[train-mlp-{mode}] Saved {model_path} | val_auc={metrics['val_auc']:.4f} "
        f"(linear={metrics['linear_val_auc']:.4f}) val_bce={metrics['val_bce']:.4f} "
        f"(linear={metrics['linear_val_bce']:.4f})",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Tier 2 Blend Sweep + Tier 3 Search Successive Halving (sha-base / sha-seafarers)
# ---------------------------------------------------------------------------

def run_sha_base(*, workers: int, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "base_sha_games.jsonl"
    summary_path = out_dir / "base_sha_summary.json"
    theta = list(load_base_theta())

    # Stage 1: MLP blend sweep on validation (200 games each)
    s1_tasks = derive_panel_tasks(SHA_BASE_STAGE1_PANELS)
    alphas = (0.0, 0.25, 0.5, 1.0) if BASE_MLP_PATH.exists() else (0.0,)
    s1_summary: dict[str, Any] = {}
    s1_jobs: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    for alpha in alphas:
        spec = {"kind": "base_dynamic", "theta": theta, "mlp_alpha": alpha}
        for t in s1_tasks:
            s1_jobs.append((t, spec, False))

    print(f"[sha-base] Stage 1 MLP sweep: alphas={alphas} x {len(s1_tasks)} games", flush=True)
    s1_rows = run_eval_jobs(s1_jobs, workers=workers, cache_path=cache_path)
    for idx, alpha in enumerate(alphas):
        sub = s1_rows[idx * len(s1_tasks) : (idx + 1) * len(s1_tasks)]
        s1_summary[str(alpha)] = _summarize_eval_rows(sub)
        print(f"[sha-base] Stage 1 alpha={alpha:<4} exc={s1_summary[str(alpha)]['win_excess']:+.4f}", flush=True)

    best_alpha_str = max(s1_summary, key=lambda k: (s1_summary[k]["win_excess"], -float(k)))
    best_alpha = float(best_alpha_str)

    # Stage 2: Tier-3 search SHA
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("base_dynamic", {"kind": "base_dynamic", "theta": theta, "mlp_alpha": 0.0}),
        ("search_m005_d4_mlp", {"kind": "base_search", "theta": theta, "margin": 0.05, "max_depth": 4, "beam_width": 8, "mlp_alpha": best_alpha}),
        ("search_m015_d4_mlp", {"kind": "base_search", "theta": theta, "margin": 0.15, "max_depth": 4, "beam_width": 8, "mlp_alpha": best_alpha}),
        ("search_m025_d3_mlp", {"kind": "base_search", "theta": theta, "margin": 0.25, "max_depth": 3, "beam_width": 8, "mlp_alpha": best_alpha}),
    ]
    if best_alpha > 0.0:
        candidates.extend([
            ("search_m005_d4_nomlp", {"kind": "base_search", "theta": theta, "margin": 0.05, "max_depth": 4, "beam_width": 8, "mlp_alpha": 0.0}),
            ("search_m015_d4_nomlp", {"kind": "base_search", "theta": theta, "margin": 0.15, "max_depth": 4, "beam_width": 8, "mlp_alpha": 0.0}),
            ("search_m025_d3_nomlp", {"kind": "base_search", "theta": theta, "margin": 0.25, "max_depth": 3, "beam_width": 8, "mlp_alpha": 0.0}),
        ])

    # Rung 1 (160 games 4p+3p)
    r1_tasks = derive_panel_tasks(SHA_BASE_RUNG1_PANELS)
    r1_jobs = [(t, spec, True) for _, spec in candidates for t in r1_tasks]
    print(f"[sha-base] Rung 1: {len(candidates)} candidates x {len(r1_tasks)} games", flush=True)
    r1_rows = run_eval_jobs(r1_jobs, workers=workers, cache_path=cache_path)
    r1_summary: dict[str, Any] = {}
    for idx, (name, spec) in enumerate(candidates):
        sub = r1_rows[idx * len(r1_tasks) : (idx + 1) * len(r1_tasks)]
        s = _summarize_eval_rows(sub)
        s["spec"] = spec
        r1_summary[name] = s
        print(
            f"[sha-base] R1 {name:22s} exc={s['win_excess']:+.4f} "
            f"p50={s.get('decision_ms_median')}ms p95={s.get('decision_ms_p95')}ms "
            f"ov={s.get('overturn_rate')}",
            flush=True,
        )

    ranked_r1 = sorted(candidates, key=lambda item: r1_summary[item[0]]["win_excess"], reverse=True)
    top2 = ranked_r1[:2]

    # Rung 2 (360 games 4p+3p)
    r2_tasks = derive_panel_tasks(SHA_BASE_RUNG2_PANELS)
    r2_jobs = [(t, spec, True) for _, spec in top2 for t in r2_tasks]
    print(f"[sha-base] Rung 2: {[n for n, _ in top2]} x {len(r2_tasks)} games", flush=True)
    r2_rows = run_eval_jobs(r2_jobs, workers=workers, cache_path=cache_path)
    r2_summary: dict[str, Any] = {}
    for idx, (name, spec) in enumerate(top2):
        sub = r2_rows[idx * len(r2_tasks) : (idx + 1) * len(r2_tasks)]
        s = _summarize_eval_rows(sub)
        s["spec"] = spec
        r2_summary[name] = s
        print(
            f"[sha-base] R2 {name:22s} exc={s['win_excess']:+.4f} "
            f"p50={s.get('decision_ms_median')}ms p95={s.get('decision_ms_p95')}ms "
            f"ov={s.get('overturn_rate')}",
            flush=True,
        )

    winner_name, winner_spec = max(top2, key=lambda item: r2_summary[item[0]]["win_excess"])
    # Pick best search config for BASE_SEARCH_PATH (even if baseline wins, record best search params + winner_name)
    search_spec = winner_spec if winner_spec["kind"] == "base_search" else next(
        (sp for _, sp in ranked_r1 if sp["kind"] == "base_search"),
        {"beam_width": 8, "max_depth": 4, "margin": 0.15, "mlp_alpha": best_alpha},
    )
    frozen = {
        "mode": "base",
        "winner_name": winner_name,
        "mlp_alpha": best_alpha,
        "search_mlp_alpha": float(search_spec.get("mlp_alpha", best_alpha)),
        "beam_width": int(search_spec.get("beam_width", 8)),
        "max_depth": int(search_spec.get("max_depth", 4)),
        "margin": float(search_spec.get("margin", 0.15)),
        "stage1_summary": s1_summary,
        "rung1_summary": r1_summary,
        "rung2_summary": r2_summary,
    }
    BASE_SEARCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASE_SEARCH_PATH.write_text(json.dumps(frozen, indent=2) + "\n")
    summary_path.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"[sha-base] Froze winner={winner_name} -> {BASE_SEARCH_PATH}", flush=True)
    return frozen


def run_sha_seafarers(*, workers: int, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "seafarers_sha_games.jsonl"
    summary_path = out_dir / "seafarers_sha_summary.json"
    theta = list(load_seafarers_theta())

    # Stage 1: MLP blend sweep on validation (200 games each)
    s1_tasks = derive_panel_tasks(SHA_SEAFARERS_STAGE1_PANELS)
    alphas = (0.0, 0.25, 0.5, 1.0) if SEAFARERS_MLP_PATH.exists() else (0.0,)
    s1_summary: dict[str, Any] = {}
    s1_jobs = [(t, {"kind": "seafarers_dynamic", "theta": theta, "mlp_alpha": a}, False) for a in alphas for t in s1_tasks]

    print(f"[sha-seafarers] Stage 1 MLP sweep: alphas={alphas} x {len(s1_tasks)} games", flush=True)
    s1_rows = run_eval_jobs(s1_jobs, workers=workers, cache_path=cache_path)
    for idx, alpha in enumerate(alphas):
        sub = s1_rows[idx * len(s1_tasks) : (idx + 1) * len(s1_tasks)]
        s1_summary[str(alpha)] = _summarize_eval_rows(sub)
        print(f"[sha-seafarers] Stage 1 alpha={alpha:<4} exc={s1_summary[str(alpha)]['win_excess']:+.4f}", flush=True)

    best_alpha_str = max(s1_summary, key=lambda k: (s1_summary[k]["win_excess"], -float(k)))
    best_alpha = float(best_alpha_str)

    # Stage 2: Tier-3 search SHA
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("seafarers_dynamic", {"kind": "seafarers_dynamic", "theta": theta, "mlp_alpha": 0.0}),
        ("puct_d4_i32_mlp", {"kind": "seafarers_puct", "theta": theta, "depth": 4, "iterations": 32, "c_puct": 0.28, "mlp_alpha": best_alpha}),
    ]
    if best_alpha > 0.0:
        candidates.append(
            ("puct_d4_i32_nomlp", {"kind": "seafarers_puct", "theta": theta, "depth": 4, "iterations": 32, "c_puct": 0.28, "mlp_alpha": 0.0})
        )
    candidates.extend([
        ("rollout_h2_d4_m03_mlp", {"kind": "seafarers_rollout", "theta": theta, "horizon": 2, "determinizations": 4, "margin": 0.3, "top_k": 4, "time_budget_s": 1.2, "mlp_alpha": best_alpha}),
        ("rollout_h2_d3_m02_nomlp", {"kind": "seafarers_rollout", "theta": theta, "horizon": 2, "determinizations": 3, "margin": 0.2, "top_k": 4, "time_budget_s": 1.2, "mlp_alpha": 0.0}),
    ])

    # Rung 1 (120 games NS 4p+3p)
    r1_tasks = derive_panel_tasks(SHA_SEAFARERS_RUNG1_PANELS)
    r1_jobs = [(t, spec, True) for _, spec in candidates for t in r1_tasks]
    print(f"[sha-seafarers] Rung 1: {len(candidates)} candidates x {len(r1_tasks)} games", flush=True)
    r1_rows = run_eval_jobs(r1_jobs, workers=workers, cache_path=cache_path)
    r1_summary: dict[str, Any] = {}
    for idx, (name, spec) in enumerate(candidates):
        sub = r1_rows[idx * len(r1_tasks) : (idx + 1) * len(r1_tasks)]
        s = _summarize_eval_rows(sub)
        s["spec"] = spec
        r1_summary[name] = s
        print(
            f"[sha-seafarers] R1 {name:24s} exc={s['win_excess']:+.4f} "
            f"p50={s.get('decision_ms_median')}ms p95={s.get('decision_ms_p95')}ms "
            f"ov={s.get('overturn_rate')}",
            flush=True,
        )

    ranked_r1 = sorted(candidates, key=lambda item: r1_summary[item[0]]["win_excess"], reverse=True)
    top2 = ranked_r1[:2]

    # Rung 2 (240 games NS 4p+3p + Fog 4p)
    r2_tasks = derive_panel_tasks(SHA_SEAFARERS_RUNG2_PANELS)
    r2_jobs = [(t, spec, True) for _, spec in top2 for t in r2_tasks]
    print(f"[sha-seafarers] Rung 2: {[n for n, _ in top2]} x {len(r2_tasks)} games", flush=True)
    r2_rows = run_eval_jobs(r2_jobs, workers=workers, cache_path=cache_path)
    r2_summary: dict[str, Any] = {}
    for idx, (name, spec) in enumerate(top2):
        sub = r2_rows[idx * len(r2_tasks) : (idx + 1) * len(r2_tasks)]
        s = _summarize_eval_rows(sub)
        s["spec"] = spec
        r2_summary[name] = s
        print(
            f"[sha-seafarers] R2 {name:24s} exc={s['win_excess']:+.4f} "
            f"p50={s.get('decision_ms_median')}ms p95={s.get('decision_ms_p95')}ms "
            f"ov={s.get('overturn_rate')}",
            flush=True,
        )

    winner_name, winner_spec = max(top2, key=lambda item: r2_summary[item[0]]["win_excess"])
    best_puct = next((sp for _, sp in ranked_r1 if sp["kind"] == "seafarers_puct"), None)
    best_rollout = next((sp for _, sp in ranked_r1 if sp["kind"] == "seafarers_rollout"), None)
    if winner_spec["kind"] == "seafarers_puct":
        best_variant = "puct"
        best_puct = winner_spec
    elif winner_spec["kind"] == "seafarers_rollout":
        best_variant = "rollout"
        best_rollout = winner_spec
    else:
        best_variant = "puct" if (best_puct and (not best_rollout or ranked_r1.index(next(x for x in ranked_r1 if x[1] is best_puct)) < ranked_r1.index(next(x for x in ranked_r1 if x[1] is best_rollout)))) else "rollout"

    frozen = {
        "mode": "seafarers",
        "winner_name": winner_name,
        "best_variant": best_variant,
        "mlp_alpha": best_alpha,
        "puct": {
            "depth": int(best_puct["depth"]),
            "iterations": int(best_puct["iterations"]),
            "c_puct": float(best_puct["c_puct"]),
            "mlp_alpha": float(best_puct["mlp_alpha"]),
        } if best_puct else {},
        "rollout": {
            "top_k": int(best_rollout["top_k"]),
            "determinizations": int(best_rollout["determinizations"]),
            "horizon": int(best_rollout["horizon"]),
            "margin": float(best_rollout["margin"]),
            "time_budget_s": float(best_rollout["time_budget_s"]),
            "mlp_alpha": float(best_rollout["mlp_alpha"]),
        } if best_rollout else {},
        "stage1_summary": s1_summary,
        "rung1_summary": r1_summary,
        "rung2_summary": r2_summary,
    }
    SEAFARERS_SEARCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEAFARERS_SEARCH_PATH.write_text(json.dumps(frozen, indent=2) + "\n")
    summary_path.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"[sha-seafarers] Froze winner={winner_name} (variant={best_variant}) -> {SEAFARERS_SEARCH_PATH}", flush=True)
    return frozen


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible, resumable 3-tier tuning for Dynamic Objectives (Base & Seafarers)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check-seeds", help="Verify zero seed overlap across internal ranges and committed specs.")
    p_chk.add_argument("--max-generations", type=int, default=RESERVED_CMA_GENS)

    for cmd_name in ("cma-base", "cma-seafarers"):
        p = sub.add_parser(cmd_name, help=f"Run Tier-1 CRN CMA-ES + disjoint validation for {cmd_name[4:]}.")
        p.add_argument("--generations", type=int, default=6)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--out", type=Path, default=Path("work/dynamic-tuning"))
        p.add_argument("--sigma0", type=float, default=0.45)
        p.add_argument("--lam", type=int, default=10)

    for cmd_name in ("train-mlp-base", "train-mlp-seafarers"):
        p = sub.add_parser(cmd_name, help=f"Collect mixed-archetype snapshots and train Tier-2 StateValueMLP ({cmd_name[10:]}).")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--out", type=Path, default=Path("work/dynamic-tuning"))
        p.add_argument("--samples-per-game", type=int, default=14)

    for cmd_name in ("sha-base", "sha-seafarers"):
        p = sub.add_parser(cmd_name, help=f"Run Stage-1 MLP alpha sweep + Stage-2 Tier-3 search SHA ({cmd_name[4:]}).")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--out", type=Path, default=Path("work/dynamic-tuning"))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "check-seeds":
        res = check_seeds(max_generations=args.max_generations)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "cma-base":
        run_cma("base", generations=args.generations, workers=args.workers, out_dir=args.out, sigma0=args.sigma0, lam=args.lam)
        return 0
    if args.cmd == "cma-seafarers":
        run_cma("seafarers", generations=args.generations, workers=args.workers, out_dir=args.out, sigma0=args.sigma0, lam=args.lam)
        return 0
    if args.cmd == "train-mlp-base":
        run_train_mlp("base", workers=args.workers, out_dir=args.out, samples_per_game=args.samples_per_game)
        return 0
    if args.cmd == "train-mlp-seafarers":
        run_train_mlp("seafarers", workers=args.workers, out_dir=args.out, samples_per_game=args.samples_per_game)
        return 0
    if args.cmd == "sha-base":
        run_sha_base(workers=args.workers, out_dir=args.out)
        return 0
    if args.cmd == "sha-seafarers":
        run_sha_seafarers(workers=args.workers, out_dir=args.out)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
