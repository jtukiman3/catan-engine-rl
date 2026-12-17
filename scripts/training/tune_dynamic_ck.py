"""Reproducible, resumable tuning pipeline for Dynamic C&K / Combined policies (``catan_engine.dynamic_ck``).

Subcommands:
  check-seeds   Verify the 87_000_000..88_999_999 namespace: no internal collisions, no overlap with the
                Base/Seafarers tuning block (85_000_000..86_999_999, incl. its derived seeds) and no overlap
                with any board seed in experiments/specs/*.json, the run index or the overfit holdout ledger.
  cma-ck        Tier-1 CRN CMA-ES (clamped 8-D theta) + disjoint validation -> models/dynamic-ck-v1.json.
  cma-combined  Same for Combined (Seafarers + C&K) -> models/dynamic-combined-v1.json.
  sha-ck        DynamicCKSearchV3 successive halving on base C&K -> models/dynamic-ck-search-v1.json.
  sha-combined  DynamicCKSearchV3 successive halving on NS/TTD Combined -> models/dynamic-combined-search-v1.json.

Every game is content-addressed (task + candidate spec) in a JSONL cache, and CMA-ES state is saved after
every generation, so any interrupted run resumes where it stopped. ``--dry-run`` (with ``--max-boards`` /
``--max-configs``) writes everything, including the frozen model JSON, under ``<out>/dry-run`` and never
touches ``src/catan_engine/models``.

Training fitness (CMA only, shaped, cheap -- straight from the Rust env, no replay serialization):
  win_excess (mean over panels of win_rate - 1/players) + 0.06 * vp_margin_norm + 0.04 * blowout_rate
  - 0.08 * disaster_loss_rate - 0.002 * |theta|^2
Validation / SHA selection uses the unshaped panel-mean win_excess only.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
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
from catan_engine.carbon_policies import MODELS  # noqa: E402
from catan_engine.dynamic_ck import (  # noqa: E402
    DEFAULT_PRIOR_CK,
    REGIME_NAMES_CK,
    ZERO_THETA_CK,
    DynamicCKBuilder,
    DynamicCKSearchV3,
    DynamicCKSmartSetup,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CK_DYNAMIC_PATH = MODELS / "dynamic-ck-v1.json"
COMBINED_DYNAMIC_PATH = MODELS / "dynamic-combined-v1.json"
CK_SEARCH_PATH = MODELS / "dynamic-ck-search-v1.json"
COMBINED_SEARCH_PATH = MODELS / "dynamic-combined-search-v1.json"
DEFAULT_OUT = Path("work/tuning/dynamic_ck")
BASE_TUNER_SCRIPT = SCRIPTS_DIR / "tune_dynamic_objectives.py"

# ---------------------------------------------------------------------------
# Seed namespace (87_000_000..88_999_999)
# ---------------------------------------------------------------------------

SEED_NAMESPACE_MIN = 87_000_000
SEED_NAMESPACE_MAX = 89_000_000  # exclusive
BASE_TUNING_BLOCK = (85_000_000, 87_000_000)  # Base/Seafarers tuning block, exclusive upper bound
RESERVED_CMA_GENS = 64
CMA_RNG_SEED = {"ck": 87_000_001, "combined": 87_000_002}

# ---------------------------------------------------------------------------
# Clamped 8-D regime bounds (Base tuning lesson: unbounded hand_risk_tempo went to -0.82)
# ---------------------------------------------------------------------------

THETA_BOUNDS: tuple[tuple[float, float], ...] = (
    (-2.0, 2.0),   # closing_focus
    (-2.0, 2.0),   # comeback_swing
    (-2.0, 2.0),   # comeback_engine
    (-2.0, 2.0),   # award_lock
    (-2.0, 2.0),   # saturation_pivot
    (-0.1, 2.0),   # hand_risk_tempo (7-card discipline may not be thrown away)
    (-0.2, 2.0),   # early_city_shield (meaningful or off)
    (-1.0, 2.0),   # metropolis_lock
)
assert len(THETA_BOUNDS) == len(REGIME_NAMES_CK)

# ---------------------------------------------------------------------------
# Opponents
# ---------------------------------------------------------------------------

OPPONENT_PATHS: dict[str, str] = {
    "ck_carbon": "catan_engine.carbon_policies:ck_carbon",
    "combined_carbon": "catan_engine.carbon_policies:combined_carbon",
    "ck_metro_rusher": "catan_engine.sparring:ck_metro_rusher",
    "ck_knight_punisher": "catan_engine.sparring:ck_knight_punisher",
    "ck_expander": "catan_engine.sparring:ck_expander",
}

CK3 = ("ck_carbon",) * 3
CB3 = ("combined_carbon",) * 3
CB2 = ("combined_carbon",) * 2

# ---------------------------------------------------------------------------
# Panels (each board is played once per focal seat: games = boards * players)
# ---------------------------------------------------------------------------

CMA_CK_TRAIN_PANELS = (
    {"panel": "ck_4p_mirror", "scenario": "base", "players": 4, "base": 87_100_000, "boards": 12, "opponents": CK3},
    {"panel": "ck_4p_mixed", "scenario": "base", "players": 4, "base": 87_110_000, "boards": 10,
     "opponents": ("ck_metro_rusher", "ck_knight_punisher", "ck_expander")},
    {"panel": "ck_3p_mirror", "scenario": "base", "players": 3, "base": 87_120_000, "boards": 12,
     "opponents": ("ck_carbon",) * 2},
    {"panel": "ck_6p_mirror", "scenario": "base", "players": 6, "base": 87_130_000, "boards": 5,
     "opponents": ("ck_carbon",) * 5},
)  # 48 + 40 + 36 + 30 = 154 games per candidate

CMA_CK_VAL_PANELS = (
    {"panel": "ck_4p_mirror_val", "scenario": "base", "players": 4, "base": 87_150_000, "boards": 25, "opponents": CK3},
    {"panel": "ck_4p_mixed_val", "scenario": "base", "players": 4, "base": 87_160_000, "boards": 20,
     "opponents": ("ck_metro_rusher", "ck_knight_punisher", "ck_expander")},
    {"panel": "ck_3p_mirror_val", "scenario": "base", "players": 3, "base": 87_170_000, "boards": 30,
     "opponents": ("ck_carbon",) * 2},
    {"panel": "ck_6p_mirror_val", "scenario": "base", "players": 6, "base": 87_180_000, "boards": 8,
     "opponents": ("ck_carbon",) * 5},
)  # 100 + 80 + 90 + 48 = 318 games per finalist

CMA_COMBINED_TRAIN_PANELS = (
    {"panel": "ns_4p_mirror", "scenario": "new-shores", "players": 4, "base": 87_200_000, "boards": 10, "opponents": CB3},
    {"panel": "fog_4p_mirror", "scenario": "fog-islands", "players": 4, "base": 87_210_000, "boards": 8, "opponents": CB3},
    {"panel": "ttd_4p_mirror", "scenario": "through-the-desert", "players": 4, "base": 87_220_000, "boards": 8,
     "opponents": CB3},
    {"panel": "ns_3p_mirror", "scenario": "new-shores", "players": 3, "base": 87_230_000, "boards": 8, "opponents": CB2},
)  # 40 + 32 + 32 + 24 = 128 games per candidate

CMA_COMBINED_VAL_PANELS = (
    {"panel": "ns_4p_val", "scenario": "new-shores", "players": 4, "base": 87_250_000, "boards": 20, "opponents": CB3},
    {"panel": "fog_4p_val", "scenario": "fog-islands", "players": 4, "base": 87_260_000, "boards": 15, "opponents": CB3},
    {"panel": "ttd_4p_val", "scenario": "through-the-desert", "players": 4, "base": 87_270_000, "boards": 15,
     "opponents": CB3},
    {"panel": "oc_4p_val", "scenario": "oceania", "players": 4, "base": 87_280_000, "boards": 12, "opponents": CB3},
    {"panel": "ns_3p_val", "scenario": "new-shores", "players": 3, "base": 87_290_000, "boards": 12, "opponents": CB2},
)  # 80 + 60 + 60 + 48 + 36 = 284 games per finalist

SHA_CK_RUNG1_PANELS = (
    {"panel": "ck_4p_r1", "scenario": "base", "players": 4, "base": 88_100_000, "boards": 16, "opponents": CK3},
    {"panel": "ck_3p_r1", "scenario": "base", "players": 3, "base": 88_110_000, "boards": 12,
     "opponents": ("ck_carbon",) * 2},
)  # 64 + 36 = 100 games per config

SHA_CK_RUNG2_PANELS = (
    {"panel": "ck_4p_r2", "scenario": "base", "players": 4, "base": 88_120_000, "boards": 35, "opponents": CK3},
    {"panel": "ck_3p_r2", "scenario": "base", "players": 3, "base": 88_130_000, "boards": 20,
     "opponents": ("ck_carbon",) * 2},
    {"panel": "ck_6p_r2", "scenario": "base", "players": 6, "base": 88_140_000, "boards": 6,
     "opponents": ("ck_carbon",) * 5},
)  # 140 + 60 + 36 = 236 games per finalist

SHA_COMBINED_RUNG1_PANELS = (
    {"panel": "ns_4p_r1", "scenario": "new-shores", "players": 4, "base": 88_200_000, "boards": 12, "opponents": CB3},
    {"panel": "ttd_4p_r1", "scenario": "through-the-desert", "players": 4, "base": 88_210_000, "boards": 8,
     "opponents": CB3},
)  # 48 + 32 = 80 games per config

SHA_COMBINED_RUNG2_PANELS = (
    {"panel": "ns_4p_r2", "scenario": "new-shores", "players": 4, "base": 88_220_000, "boards": 25, "opponents": CB3},
    {"panel": "ttd_4p_r2", "scenario": "through-the-desert", "players": 4, "base": 88_230_000, "boards": 15,
     "opponents": CB3},
    {"panel": "ns_3p_r2", "scenario": "new-shores", "players": 3, "base": 88_240_000, "boards": 12, "opponents": CB2},
)  # 100 + 60 + 36 = 196 games per finalist

# Search configurations (SearchPolicyV3 scope: base / new-shores / four-islands / through-the-desert only).
V3_CK_VALUE_SCENARIOS = ("base", "new-shores", "four-islands", "through-the-desert")


def _cfg(it: int, d: int, c: float, ckv: bool, w: float, m: float) -> tuple[str, dict[str, Any]]:
    name = f"i{it}_d{d}_c{int(round(c * 100)):02d}_{'v' + str(int(round(w * 100))) if ckv else 'nov'}_m{m:g}"
    return name, {"iterations": it, "depth": d, "c_puct": c, "use_ck_value": ckv,
                  "ck_value_weight": w if ckv else 0.0, "search_margin": m}


SHA_CK_CONFIGS = (
    _cfg(32, 4, 0.28, True, 0.35, 0.0),   # ck_carbon_search_v3 reference settings
    _cfg(32, 4, 0.28, False, 0.0, 0.0),   # same without V_ck
    _cfg(48, 4, 0.28, True, 0.35, 1.5),   # deeper budget + fast path
    _cfg(24, 3, 0.22, True, 0.20, 0.0),   # cheap, greedy, light V_ck
    _cfg(32, 3, 0.40, True, 0.50, 0.0),   # exploratory, heavy V_ck
    _cfg(48, 3, 0.22, True, 0.50, 3.0),   # big budget, heavy V_ck, aggressive fast path
    _cfg(24, 4, 0.40, False, 0.0, 1.5),   # cheap no-V_ck exploratory
    _cfg(32, 4, 0.28, True, 0.20, 3.0),   # light V_ck, aggressive fast path
)

SHA_COMBINED_CONFIGS = (
    _cfg(32, 4, 0.28, False, 0.0, 0.0),
    _cfg(32, 4, 0.28, True, 0.35, 0.0),
    _cfg(24, 3, 0.28, False, 0.0, 1.5),
    _cfg(24, 3, 0.28, True, 0.35, 1.5),
    _cfg(32, 4, 0.40, False, 0.0, 3.0),
    _cfg(32, 4, 0.40, True, 0.35, 3.0),
    _cfg(24, 4, 0.40, True, 0.35, 0.0),
    _cfg(32, 3, 0.28, True, 0.35, 1.5),
)

# Training fitness coefficients
FIT_VP_MARGIN = 0.06
FIT_BLOWOUT = 0.04
FIT_DISASTER = 0.08
FIT_L2 = 0.002
BLOWOUT_MARGIN = 4.0
DISASTER_MARGIN = -6.0


# ---------------------------------------------------------------------------
# Seed derivation & verification
# ---------------------------------------------------------------------------

def _cap_panels(panels: tuple[dict[str, Any], ...], max_boards: int | None) -> tuple[dict[str, Any], ...]:
    if not max_boards:
        return panels
    return tuple({**p, "boards": min(int(p["boards"]), int(max_boards))} for p in panels)


def derive_panel_tasks(panels, *, gen_offset: int = 0, expand_seats: bool = True) -> list[dict[str, Any]]:
    """Expand panels into concrete CRN game tasks (same derivation as tune_dynamic_objectives / experiments)."""
    tasks: list[dict[str, Any]] = []
    for p in panels:
        base = int(p["base"]) + int(gen_offset)
        players = int(p["players"])
        board_start = int(p.get("board_start", 0))
        count = int(p.get("boards", p.get("games", 0)))
        used_b: set[int] = set()
        used_d: set[int] = set()
        for i in range(board_start + count):
            board_seed = experiments._derive(base, f"board|{i}", used_b)
            game_seed = experiments._derive(base, f"dice|{i}|0", used_d)
            if i < board_start:
                continue
            common = {"panel": p["panel"], "scenario": str(p["scenario"]), "players": players, "board": i,
                      "board_seed": board_seed, "seed": game_seed}
            if expand_seats:
                for seat in range(players):
                    tasks.append({**common, "seat": seat, "opponents": list(p.get("opponents", ()))})
            else:
                tasks.append(common)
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
    used_b: set[int] = set()
    used_d: set[int] = set()
    seeds: set[int] = set()
    if entry.get("mode", "random") == "random":
        for i in range(count):
            seeds.add(experiments._derive(base, f"board|{i}", used_b))
    for i in range(count):
        for d in range(dice):
            seeds.add(experiments._derive(base, f"dice|{i}|{d}", used_d))
    return seeds


def _base_tuner_panels() -> dict[str, tuple]:
    """Panel tables of the Base/Seafarers tuner, parsed (not imported: its imports are being rewired)."""
    tree = ast.parse(BASE_TUNER_SCRIPT.read_text())
    out: dict[str, tuple] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith("_PANELS") and name.startswith(("CMA_", "MLP_", "SHA_")):
                out[name] = ast.literal_eval(node.value)
    if not out:
        raise AssertionError(f"no panel tables found in {BASE_TUNER_SCRIPT}")
    return out


def _cma_buckets(prefix: str, train, val, max_generations: int, bases: dict, derived: dict) -> None:
    tb: set[int] = set()
    td: set[int] = set()
    for g in range(max_generations):
        tb |= {int(p["base"]) + g for p in train}
        td |= _task_seed_set(derive_panel_tasks(train, gen_offset=g))
    bases[f"{prefix}:train"] = tb
    derived[f"{prefix}:train"] = td
    bases[f"{prefix}:val"] = {int(p["base"]) for p in val}
    derived[f"{prefix}:val"] = _task_seed_set(derive_panel_tasks(val))


def check_seeds(max_generations: int = RESERVED_CMA_GENS) -> dict[str, Any]:
    bases: dict[str, set[int]] = {}
    derived: dict[str, set[int]] = {}
    _cma_buckets("cma-ck", CMA_CK_TRAIN_PANELS, CMA_CK_VAL_PANELS, max_generations, bases, derived)
    _cma_buckets("cma-combined", CMA_COMBINED_TRAIN_PANELS, CMA_COMBINED_VAL_PANELS, max_generations, bases, derived)
    for name, panels in (("sha-ck:rung1", SHA_CK_RUNG1_PANELS), ("sha-ck:rung2", SHA_CK_RUNG2_PANELS),
                         ("sha-combined:rung1", SHA_COMBINED_RUNG1_PANELS),
                         ("sha-combined:rung2", SHA_COMBINED_RUNG2_PANELS)):
        bases[name] = {int(p["base"]) for p in panels}
        derived[name] = _task_seed_set(derive_panel_tasks(panels))
    bases["cma-rng"] = set(CMA_RNG_SEED.values())

    # 1. Namespace + internal collisions
    for bucket, values in bases.items():
        for b in values:
            if not (SEED_NAMESPACE_MIN <= b < SEED_NAMESPACE_MAX):
                raise AssertionError(f"base seed {b} in {bucket} outside [{SEED_NAMESPACE_MIN}, {SEED_NAMESPACE_MAX})")
    names = list(bases)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if bases[a] & bases[b]:
                raise AssertionError(f"internal base seed overlap {a} / {b}: {sorted(bases[a] & bases[b])[:5]}")
    names = list(derived)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if derived[a] & derived[b]:
                raise AssertionError(f"internal derived seed overlap {a} / {b}: {sorted(derived[a] & derived[b])[:5]}")
    all_bases = set().union(*bases.values())
    all_derived = set().union(*derived.values())
    if all_bases & all_derived:
        raise AssertionError(f"base/derived overlap: {sorted(all_bases & all_derived)[:5]}")

    # 2. Base/Seafarers tuning block 85_000_000..86_999_999 (range + its actual base and derived seeds)
    lo, hi = BASE_TUNING_BLOCK
    in_block = sorted(s for s in all_bases | all_derived if lo <= s < hi)
    if in_block:
        raise AssertionError(f"seeds inside the Base/Seafarers block [{lo}, {hi}): {in_block[:5]}")
    other_bases: set[int] = set()
    other_derived: set[int] = set()
    for pname, panels in _base_tuner_panels().items():
        expand = not pname.startswith("MLP_")
        gens = max_generations if pname.endswith("_TRAIN_PANELS") else 1
        for g in range(gens):
            other_bases |= {int(p["base"]) + g for p in panels}
            other_derived |= _task_seed_set(derive_panel_tasks(panels, gen_offset=g, expand_seats=expand))
    ov = (all_bases | all_derived) & (other_bases | other_derived)
    if ov:
        raise AssertionError(f"overlap with the Base/Seafarers tuner seeds: {sorted(ov)[:5]}")

    # 3. Every board seed in experiments/specs/*.json, the run index and the overfit holdout ledger
    entries = overfit.collect()
    for e in entries:
        ebase = int(e["seed"])
        if ebase in all_bases or ebase in all_derived:
            raise AssertionError(f"base seed {ebase} overlaps {e.get('source')}:{e.get('name')} ({e.get('path')})")
        hit = all_derived & _entry_derived_seeds(e)
        if hit:
            raise AssertionError(f"derived seed overlap with {e.get('source')}:{e.get('name')} ({e.get('path')}): "
                                 f"{sorted(hit)[:5]}")
        if (e.get("source") == "spec" and SEED_NAMESPACE_MIN <= ebase < SEED_NAMESPACE_MAX):
            raise AssertionError(f"spec {e.get('path')} uses base seed {ebase} inside the C&K tuning namespace")

    sources: dict[str, int] = {}
    for e in entries:
        sources[str(e.get("source"))] = sources.get(str(e.get("source")), 0) + 1
    return {
        "status": "ok",
        "namespace": [SEED_NAMESPACE_MIN, SEED_NAMESPACE_MAX - 1],
        "reserved_cma_generations": max_generations,
        "internal_collisions": 0,
        "base_block_overlaps": 0,
        "base_tuner_seeds_checked": len(other_bases | other_derived),
        "ledger_overlaps": 0,
        "overfit_entries_checked": len(entries),
        "overfit_entries_by_source": sources,
        "internal_derived_counts": {k: len(v) for k, v in derived.items()},
    }


# ---------------------------------------------------------------------------
# Candidate construction & game execution
# ---------------------------------------------------------------------------

def clip_theta(x) -> tuple[float, ...]:
    return tuple(round(float(min(hi, max(lo, float(v)))), 6) for v, (lo, hi) in zip(x, THETA_BOUNDS))


def _job_id(task: dict[str, Any], cand: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({"task": task, "cand": cand}, sort_keys=True).encode()).hexdigest()[:24]


_SEARCH_PARAMS = set(inspect.signature(DynamicCKSearchV3.__init__).parameters)


def _make_focal_agent(cand: dict[str, Any], seed: int):
    """Mirror of ``dynamic_ck.ck_dynamic_policy`` (scenario=None) built from a JSON candidate spec."""
    mode = cand["mode"]
    body = DynamicCKBuilder(seed, theta=tuple(float(x) for x in cand["theta"]), mode=mode, scenario=None)
    policy = body
    if cand["kind"] == "ck_search":
        opts = dict(cand["search"])
        scenarios = opts.pop("ck_value_scenarios", None)
        if scenarios is not None and "ck_value_scenarios" in _SEARCH_PARAMS:
            opts["ck_value_scenarios"] = tuple(scenarios)
        policy = DynamicCKSearchV3(body, seed, **opts)
    elif cand["kind"] != "ck_dynamic":
        raise ValueError(f"unknown candidate kind {cand['kind']!r}")
    weights = "ck-builder" if mode == "ck" else "combined-builder-random"
    return DynamicCKSmartSetup(policy, seed, weights, mode=mode, shield_weight=body.theta[6])


def _resolve_opponent(name: str, seed: int):
    return headless.resolve_policy(OPPONENT_PATHS.get(name, name))(seed)


def _city_count(view: dict, seat: int) -> int:
    return sum(1 for b in view["buildings"].values() if b["owner"] == seat and b["kind"] in ("CITY", "METROPOLIS"))


def _play_eval_job(job: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    """One game on the Rust backend (domestic_trade=False, paired turns); never raises."""
    task, cand, track_timing = job
    players = int(task["players"])
    focal = int(task["seat"])
    seed = int(task["seed"])
    started = time.perf_counter()
    times_ms: list[float] = []
    report = None
    cities_lost = 0
    target = None
    final_view = None
    try:
        env = headless.make_env(task["scenario"], players, cities_knights=True, domestic_trade=False,
                                max_steps=5000, turn_rule="paired", backend="rust", board_seed=task["board_seed"])
        obs = env.reset(seed=seed)
        target = float(obs["view"]["scenario"]["target_score"])
        agents: list[Any] = [None] * players
        agents[focal] = _make_focal_agent(cand, seed * 1009 + focal)
        for k, name in enumerate(task["opponents"]):
            s = (focal + 1 + k) % players
            agents[s] = _resolve_opponent(name, seed * 1009 + s)
        cities = 0
        while env.actor is not None:
            actor = env.actor
            if track_timing and actor == focal and obs["view"]["phase"] == "action":
                t0 = time.perf_counter()
                act = agents[actor].choose_action(obs)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                act = agents[actor].choose_action(obs)
            obs = env.step(actor, act)["observation"]
            view = (obs or {}).get("view")
            if view is not None:
                now = _city_count(view, focal)
                if now < cities:
                    cities_lost += cities - now
                cities = now
                final_view = view
        if env.failed is not None:
            raise RuntimeError(f"env failed: {env.failed}")
        game = env.game
        outcome = "completed" if env.terminated else "truncated"
        winner = game.winner
        turns = game.turn
        scores = list(game.native.scores(True)) if hasattr(game, "native") else [
            game._score(i, reveal_vp=True) for i in range(players)]
        error = None
        if track_timing:
            inner = getattr(agents[focal], "policy", None)
            if hasattr(inner, "game_report"):
                report = inner.game_report()
    except Exception as exc:
        outcome, winner, scores, turns = "error", None, None, None
        error = f"{type(exc).__name__}: {exc}"[:300]

    won = outcome == "completed" and winner == focal
    if scores is not None:
        margin = float(scores[focal]) - float(max(scores[i] for i in range(players) if i != focal))
    else:
        margin = -float(target or 13.0)
    # early_city_wipe (dynamics.py): a city lost and then 0 cities left, or neither Aqueduct nor a Metropolis.
    city_wipe = False
    if cities_lost >= 1 and final_view is not None:
        own = [b for b in final_view["buildings"].values() if b["owner"] == focal]
        on_board = sum(1 for b in own if b["kind"] in ("CITY", "METROPOLIS"))
        metro = any(b["kind"] == "METROPOLIS" for b in own)
        science = int(((final_view["players"][focal].get("improvements") or {}).get("SCIENCE", 0)))
        city_wipe = on_board == 0 or (science < 3 and not metro)
    disaster = (not won) and (margin <= DISASTER_MARGIN or city_wipe or outcome == "error")
    row: dict[str, Any] = {
        "job": _job_id(task, cand),
        "panel": task["panel"],
        "scenario": task["scenario"],
        "players": players,
        "board": task["board"],
        "board_seed": task["board_seed"],
        "seed": seed,
        "seat": focal,
        "outcome": outcome,
        "won": won,
        "winner": winner,
        "scores": scores,
        "turns": turns,
        "target": target,
        "margin": margin,
        "vp_margin_norm": round(max(-1.0, min(1.0, margin / float(target or 13.0))), 6),
        "blowout": won and margin >= BLOWOUT_MARGIN,
        "cities_lost": cities_lost,
        "city_wipe": city_wipe,
        "disaster": disaster,
        "win_excess": round((1.0 if won else 0.0) - 1.0 / players, 6),
        "error": error,
        "seconds": round(time.perf_counter() - started, 3),
    }
    if track_timing:
        ordered = sorted(times_ms)
        row["decision_ms_p50"] = round(ordered[len(ordered) // 2], 3) if ordered else None
        row["decision_ms_p95"] = round(ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))], 3) if ordered else None
        row["action_decisions"] = len(ordered)
        row["policy_report"] = report
    return row


def run_eval_jobs(jobs, workers: int, cache_path: Path) -> list[dict[str, Any]]:
    """Run jobs in parallel with a content-addressed JSONL cache (resumable; duplicate jobs run once)."""
    ids = [_job_id(t, c) for t, c, _ in jobs]
    done: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    done[row["job"]] = row
                except (json.JSONDecodeError, KeyError):
                    continue
    todo, queued = [], set()
    for job, key in zip(jobs, ids):
        if key not in done and key not in queued:
            queued.add(key)
            todo.append(job)
    if todo:
        os.environ["PYTHONHASHSEED"] = "0"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a") as sink:
            if workers <= 1:
                results = map(_play_eval_job, todo)
                for row in results:
                    done[row["job"]] = row
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
            else:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    for row in pool.map(_play_eval_job, todo, chunksize=2):
                        done[row["job"]] = row
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
    return [done[k] for k in ids]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    by_panel: dict[str, dict[str, Any]] = {}
    for pname in sorted({r["panel"] for r in rows}):
        sub = [r for r in rows if r["panel"] == pname]
        wins = sum(1 for r in sub if r["won"])
        by_panel[pname] = {"games": len(sub), "wins": wins, "win_rate": round(wins / len(sub), 4),
                           "win_excess": round(statistics.fmean(r["win_excess"] for r in sub), 5),
                           "errors": sum(1 for r in sub if r["outcome"] == "error")}
    wins = sum(1 for r in rows if r["won"])
    out: dict[str, Any] = {
        "games": n,
        "completed": sum(1 for r in rows if r["outcome"] == "completed"),
        "errors": sum(1 for r in rows if r["outcome"] == "error"),
        "wins": wins,
        "win_rate": round(wins / max(1, n), 4),
        # Panel-mean (each panel weighs equally) is the selection metric; game-mean is kept for reference.
        "win_excess": round(statistics.fmean(p["win_excess"] for p in by_panel.values()), 5) if by_panel else 0.0,
        "win_excess_game_mean": round(statistics.fmean(r["win_excess"] for r in rows), 5) if n else 0.0,
        "vp_margin_norm": round(statistics.fmean(r["vp_margin_norm"] for r in rows), 5) if n else 0.0,
        "blowout_rate": round(sum(1 for r in rows if r["blowout"]) / max(1, n), 5),
        "disaster_loss_rate": round(sum(1 for r in rows if r["disaster"]) / max(1, n), 5),
        "city_wipe_rate": round(sum(1 for r in rows if r["city_wipe"]) / max(1, n), 5),
        "by_panel": by_panel,
    }
    p50 = [r["decision_ms_p50"] for r in rows if r.get("decision_ms_p50") is not None]
    p95 = [r["decision_ms_p95"] for r in rows if r.get("decision_ms_p95") is not None]
    if p50:
        out["decision_ms_p50"] = round(statistics.median(p50), 3)
        out["decision_ms_p95"] = round(statistics.median(p95), 3)
        reports = [r["policy_report"] for r in rows if r.get("policy_report")]
        if reports:
            searches = sum(int(x.get("searches", 0)) for x in reports)
            fast = sum(int(x.get("fast_paths", 0)) for x in reports)
            out["searches"] = searches
            out["fast_paths"] = fast
            out["fast_path_rate"] = round(fast / max(1, searches + fast), 4)
            out["ck_value_errors"] = sum(int(x.get("ck_value_errors", 0)) for x in reports)
    out["seconds_per_game"] = round(statistics.fmean(r["seconds"] for r in rows), 3) if n else 0.0
    return out


def training_fitness(s: dict[str, Any], theta) -> float:
    l2 = float(sum(float(x) * float(x) for x in theta))
    return round(s["win_excess"] + FIT_VP_MARGIN * s["vp_margin_norm"] + FIT_BLOWOUT * s["blowout_rate"]
                 - FIT_DISASTER * s["disaster_loss_rate"] - FIT_L2 * l2, 6)


# ---------------------------------------------------------------------------
# Tier 1: CRN CMA-ES + disjoint validation
# ---------------------------------------------------------------------------

def _distinct(cand, existing, min_l2: float = 0.08) -> bool:
    a = np.asarray(cand, dtype=float)
    return all(float(np.linalg.norm(a - np.asarray(o, dtype=float))) >= min_l2 for o in existing)


def _paths(out_dir: Path, dry_run: bool) -> Path:
    path = out_dir / "dry-run" if dry_run else out_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_cma(mode: str, *, generations: int, popsize: int, sigma: float, workers: int, out_dir: Path,
            max_boards: int | None, dry_run: bool) -> dict[str, Any]:
    assert mode in ("ck", "combined")
    work = _paths(out_dir, dry_run)
    train_panels = _cap_panels(CMA_CK_TRAIN_PANELS if mode == "ck" else CMA_COMBINED_TRAIN_PANELS, max_boards)
    val_panels = _cap_panels(CMA_CK_VAL_PANELS if mode == "ck" else CMA_COMBINED_VAL_PANELS, max_boards)
    freeze_path = (work if dry_run else MODELS) / (CK_DYNAMIC_PATH if mode == "ck" else COMBINED_DYNAMIC_PATH).name
    state_path = work / f"cma_{mode}_state.json"
    hist_path = work / f"cma_{mode}_history.jsonl"
    cache_path = work / f"cma_{mode}_games.jsonl"
    tag = f"cma-{mode}"
    if generations > RESERVED_CMA_GENS:
        raise SystemExit(f"--generations {generations} exceeds the {RESERVED_CMA_GENS} reserved seed generations")

    if state_path.exists():
        saved = json.loads(state_path.read_text())
        if saved.get("max_boards") != max_boards:
            raise SystemExit(f"{state_path} was made with max_boards={saved.get('max_boards')}; "
                             f"use the same --max-boards or another --out")
        es = CMAES.from_state(saved["es"])
        archive: list[dict[str, Any]] = saved.get("archive", [])
        gen_best: list[dict[str, Any]] = saved.get("gen_best", [])
        print(f"[{tag}] resuming at generation {es.generation}/{generations}", flush=True)
    else:
        es = CMAES(mean=np.zeros(len(REGIME_NAMES_CK)), sigma=sigma, lam=popsize, seed=CMA_RNG_SEED[mode])
        archive, gen_best = [], []

    while es.generation < generations:
        g = es.generation
        t0 = time.perf_counter()
        raw = es.ask(inject=[ZERO_THETA_CK, DEFAULT_PRIOR_CK] if g == 0 else ())
        points = [clip_theta(p) for p in raw]
        center = clip_theta(es.mean)
        tasks = derive_panel_tasks(train_panels, gen_offset=g)
        thetas = points + [center]
        jobs = [(task, {"kind": "ck_dynamic", "mode": mode, "theta": list(th)}, False)
                for th in thetas for task in tasks]
        rows = run_eval_jobs(jobs, workers=workers, cache_path=cache_path)
        n = len(tasks)
        fits, excess = [], []
        for i, th in enumerate(points):
            s = summarize(rows[i * n:(i + 1) * n])
            f = training_fitness(s, th)
            fits.append(f)
            excess.append(s["win_excess"])
            archive.append({"gen": g, "theta": list(th), "fitness": f, "win_excess": s["win_excess"],
                            "vp_margin_norm": s["vp_margin_norm"], "blowout_rate": s["blowout_rate"],
                            "disaster_loss_rate": s["disaster_loss_rate"], "errors": s["errors"]})
        cs = summarize(rows[len(points) * n:])
        es.tell([np.asarray(p, dtype=float) for p in points], fits)  # tell the clamped points as evaluated
        b = int(np.argmax(fits))
        gen_best.append({"gen": g, "theta": list(points[b]), "fitness": fits[b], "win_excess": excess[b]})
        rec = {"gen": g, "sigma": round(es.sigma, 5), "games_per_cand": n, "center_theta": list(center),
               "center_fitness": training_fitness(cs, center), "center_win_excess": cs["win_excess"],
               "best_theta": list(points[b]), "best_fitness": fits[b], "best_win_excess": excess[b],
               "pop_fitness": fits, "pop_win_excess": excess,
               "errors": sum(1 for r in rows if r["outcome"] == "error"),
               "wall_seconds": round(time.perf_counter() - t0, 2)}
        with hist_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        archive.sort(key=lambda r: (r["fitness"], r["win_excess"]), reverse=True)
        archive = archive[:80]
        state_path.write_text(json.dumps({"mode": mode, "generations_target": generations, "popsize": es.lam,
                                          "max_boards": max_boards, "theta_bounds": THETA_BOUNDS,
                                          "es": es.state(), "archive": archive, "gen_best": gen_best}, indent=2))
        print(f"[{tag}] gen={g} best_fit={fits[b]:+.4f} best_exc={excess[b]:+.4f} "
              f"center_exc={cs['win_excess']:+.4f} sigma={es.sigma:.3f} errors={rec['errors']} "
              f"({rec['wall_seconds']}s)", flush=True)

    # ----- disjoint validation -----
    cands: list[tuple[str, tuple[float, ...]]] = [("zeros", clip_theta(ZERO_THETA_CK)),
                                                  ("prior", clip_theta(DEFAULT_PRIOR_CK))]
    seen = [th for _, th in cands]
    extra: list[tuple[str, tuple[float, ...]]] = [("cma_mean", clip_theta(es.mean))]
    if archive:
        extra.append((f"best_seen_g{archive[0]['gen']}", clip_theta(archive[0]["theta"])))
    for th_label, th in extra:
        if _distinct(th, seen):
            cands.append((th_label, th))
            seen.append(th)
    added = 0
    for item in sorted(gen_best, key=lambda r: (r["fitness"], r["win_excess"]), reverse=True):
        th = clip_theta(item["theta"])
        if _distinct(th, seen):
            added += 1
            cands.append((f"gen_best{added}_g{item['gen']}", th))
            seen.append(th)
            if added >= 3:
                break

    val_tasks = derive_panel_tasks(val_panels)
    jobs = [(task, {"kind": "ck_dynamic", "mode": mode, "theta": list(th)}, False)
            for _, th in cands for task in val_tasks]
    print(f"[{tag}] validation: {len(cands)} candidates x {len(val_tasks)} games", flush=True)
    rows = run_eval_jobs(jobs, workers=workers, cache_path=cache_path)
    n = len(val_tasks)
    val: dict[str, Any] = {}
    for i, (label, th) in enumerate(cands):
        s = summarize(rows[i * n:(i + 1) * n])
        s["theta"] = list(th)
        val[label] = s
        print(f"[{tag}] val {label:18s} exc={s['win_excess']:+.4f} wr={s['win_rate']:.4f} "
              f"games={s['games']} errors={s['errors']}", flush=True)

    zeros_exc = float(val["zeros"]["win_excess"])
    eligible = [lbl for lbl in val if float(val[lbl]["win_excess"]) >= zeros_exc]
    winner = max(eligible, key=lambda lbl: (val[lbl]["win_excess"], val[lbl]["win_rate"],
                                            -float(np.linalg.norm(val[lbl]["theta"]))))
    win_exc = float(val[winner]["win_excess"])
    frozen = {
        "mode": mode,
        "scenario": None,
        "winner_label": winner,
        "theta": val[winner]["theta"],
        "regime_names": list(REGIME_NAMES_CK),
        "theta_bounds": [list(b) for b in THETA_BOUNDS],
        "selection": "highest validation panel-mean win_excess, never below zero theta",
        "zeros_val_excess": round(zeros_exc, 5),
        "winner_val_excess": round(win_exc, 5),
        "margin_vs_zeros": round(win_exc - zeros_exc, 5),
        "winner_val_win_rate_by_panel": {k: v["win_rate"] for k, v in val[winner]["by_panel"].items()},
        "validation_summary": val,
        "training": {"generations": es.generation, "popsize": es.lam, "final_sigma": round(es.sigma, 5),
                     "games_per_candidate": len(derive_panel_tasks(train_panels)),
                     "fitness": f"win_excess + {FIT_VP_MARGIN}*vp_margin_norm + {FIT_BLOWOUT}*blowout_rate "
                                f"- {FIT_DISASTER}*disaster_loss_rate - {FIT_L2}*|theta|^2",
                     "train_panels": [dict(p, opponents=list(p["opponents"])) for p in train_panels],
                     "val_panels": [dict(p, opponents=list(p["opponents"])) for p in val_panels]},
        "dry_run": dry_run,
        "max_boards": max_boards,
    }
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"[{tag}] froze {winner} exc={win_exc:+.4f} (zeros {zeros_exc:+.4f}, margin {win_exc - zeros_exc:+.4f})"
          f" -> {freeze_path}", flush=True)
    return frozen


# ---------------------------------------------------------------------------
# Tier 3: DynamicCKSearchV3 successive halving
# ---------------------------------------------------------------------------

def _load_theta(mode: str, work: Path, dry_run: bool) -> tuple[list[float], str]:
    name = (CK_DYNAMIC_PATH if mode == "ck" else COMBINED_DYNAMIC_PATH).name
    paths = ([work / name] if dry_run else []) + [MODELS / name]
    for path in paths:
        if path.exists():
            return list(clip_theta(json.loads(path.read_text())["theta"])), str(path)
    return list(clip_theta(DEFAULT_PRIOR_CK)), "DEFAULT_PRIOR_CK"


def run_sha(mode: str, *, workers: int, out_dir: Path, max_boards: int | None, max_configs: int | None,
            dry_run: bool, keep: int = 3) -> dict[str, Any]:
    assert mode in ("ck", "combined")
    tag = f"sha-{mode}"
    work = _paths(out_dir, dry_run)
    cache_path = work / f"sha_{mode}_games.jsonl"
    state_path = work / f"sha_{mode}_state.json"
    freeze_path = (work if dry_run else MODELS) / (CK_SEARCH_PATH if mode == "ck" else COMBINED_SEARCH_PATH).name
    r1_panels = _cap_panels(SHA_CK_RUNG1_PANELS if mode == "ck" else SHA_COMBINED_RUNG1_PANELS, max_boards)
    r2_panels = _cap_panels(SHA_CK_RUNG2_PANELS if mode == "ck" else SHA_COMBINED_RUNG2_PANELS, max_boards)
    configs = list(SHA_CK_CONFIGS if mode == "ck" else SHA_COMBINED_CONFIGS)
    if max_configs:
        configs = configs[:max_configs]
    theta, theta_source = _load_theta(mode, work, dry_run)
    print(f"[{tag}] theta from {theta_source}: {theta}", flush=True)

    def spec(opts: dict[str, Any] | None) -> dict[str, Any]:
        if opts is None:
            return {"kind": "ck_dynamic", "mode": mode, "theta": theta}
        search = dict(opts)
        if mode == "combined" and search["use_ck_value"]:
            search["ck_value_scenarios"] = list(V3_CK_VALUE_SCENARIOS)
        return {"kind": "ck_search", "mode": mode, "theta": theta, "search": search}

    cands = [("no_search", spec(None))] + [(name, spec(opts)) for name, opts in configs]
    state: dict[str, Any] = {"mode": mode, "theta": theta, "theta_source": theta_source,
                             "max_boards": max_boards, "configs": [n for n, _ in cands]}

    def rung(label: str, panels, entries) -> dict[str, Any]:
        tasks = derive_panel_tasks(panels)
        jobs = [(t, sp, True) for _, sp in entries for t in tasks]
        print(f"[{tag}] {label}: {len(entries)} candidates x {len(tasks)} games", flush=True)
        rows = run_eval_jobs(jobs, workers=workers, cache_path=cache_path)
        out = {}
        for i, (name, sp) in enumerate(entries):
            s = summarize(rows[i * len(tasks):(i + 1) * len(tasks)])
            s["spec"] = sp
            out[name] = s
            print(f"[{tag}] {label} {name:24s} exc={s['win_excess']:+.4f} wr={s['win_rate']:.4f} "
                  f"p50={s.get('decision_ms_p50')}ms p95={s.get('decision_ms_p95')}ms "
                  f"fast={s.get('fast_path_rate')} errors={s['errors']}", flush=True)
        state[label] = out
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        return out

    r1 = rung("rung1", r1_panels, cands)
    ranked = sorted((c for c in cands if c[0] != "no_search"),
                    key=lambda c: (r1[c[0]]["win_excess"], r1[c[0]]["win_rate"]), reverse=True)
    finalists = ranked[:keep]
    r2 = rung("rung2", r2_panels, [cands[0]] + finalists)  # the no_search Tier-1 reference always reaches rung 2

    winner = max(r2, key=lambda n: (r2[n]["win_excess"], r2[n]["win_rate"], n == "no_search"))
    best_search = winner if winner != "no_search" else max(
        (n for n in r2 if n != "no_search"), key=lambda n: (r2[n]["win_excess"], r2[n]["win_rate"]))
    search_cfg = dict(r2[best_search]["spec"]["search"])
    if search_cfg.get("ck_value_scenarios") is None:  # record the library default actually in effect
        param = inspect.signature(DynamicCKSearchV3.__init__).parameters.get("ck_value_scenarios")
        search_cfg["ck_value_scenarios"] = list(param.default) if param is not None else None
    frozen = {
        "mode": mode,
        "winner_name": winner,
        "use_search": winner != "no_search",
        "theta": theta,
        "theta_source": theta_source,
        "best_search_name": best_search,
        "search": {**search_cfg, "ck_value_players": search_cfg.get("ck_value_players", [4]),
                   "ck_value_scenarios_supported_by_library": "ck_value_scenarios" in _SEARCH_PARAMS},
        "winner_val_excess": r2[winner]["win_excess"],
        "no_search_val_excess": r2["no_search"]["win_excess"],
        "margin_vs_no_search": round(r2[winner]["win_excess"] - r2["no_search"]["win_excess"], 5),
        "decision_ms_p50": r2[best_search].get("decision_ms_p50"),
        "decision_ms_p95": r2[best_search].get("decision_ms_p95"),
        "selection": "rung-2 panel-mean win_excess (top-3 of rung 1 + no_search reference)",
        "rung1_summary": r1,
        "rung2_summary": r2,
        "rung1_panels": [dict(p, opponents=list(p["opponents"])) for p in r1_panels],
        "rung2_panels": [dict(p, opponents=list(p["opponents"])) for p in r2_panels],
        "dry_run": dry_run,
        "max_boards": max_boards,
        "max_configs": max_configs,
    }
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"[{tag}] froze winner={winner} (best search={best_search}, "
          f"margin vs no_search {frozen['margin_vs_no_search']:+.4f}) -> {freeze_path}", flush=True)
    return frozen


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resumable C&K / Combined dynamic-policy tuning (CMA-ES + SHA).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-seeds", help="Verify seed namespace disjointness.")
    p.add_argument("--max-generations", type=int, default=RESERVED_CMA_GENS)

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--workers", type=int, default=6)
        q.add_argument("--out", type=Path, default=DEFAULT_OUT)
        q.add_argument("--max-boards", type=int, default=None, help="cap boards per panel (smoke runs)")
        q.add_argument("--dry-run", action="store_true",
                       help="write state, caches and the frozen JSON under <out>/dry-run; never touch models/")

    for name in ("cma-ck", "cma-combined"):
        q = sub.add_parser(name, help=f"Tier-1 CRN CMA-ES + disjoint validation ({name[4:]}).")
        q.add_argument("--popsize", type=int, default=10)
        q.add_argument("--generations", type=int, default=6)
        q.add_argument("--sigma", type=float, default=0.35)
        common(q)
    for name in ("sha-ck", "sha-combined"):
        q = sub.add_parser(name, help=f"Tier-3 DynamicCKSearchV3 successive halving ({name[4:]}).")
        q.add_argument("--max-configs", type=int, default=None, help="evaluate only the first N search configs")
        q.add_argument("--keep", type=int, default=3, help="rung-1 survivors (plus the no_search reference)")
        common(q)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "check-seeds":
        print(json.dumps(check_seeds(args.max_generations), indent=2))
        return 0
    mode = args.cmd.split("-", 1)[1]
    if args.cmd.startswith("cma-"):
        run_cma(mode, generations=args.generations, popsize=args.popsize, sigma=args.sigma, workers=args.workers,
                out_dir=args.out, max_boards=args.max_boards, dry_run=args.dry_run)
    else:
        run_sha(mode, workers=args.workers, out_dir=args.out, max_boards=args.max_boards,
                max_configs=args.max_configs, dry_run=args.dry_run, keep=args.keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
