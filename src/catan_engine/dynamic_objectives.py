"""Unified entry points for 3-Tier State-Conditional Dynamic Objectives, Learned Value Critics, and Search.

Covers Base CATAN (3p & 4p), Seafarers (3p & 4p), Cities & Knights and Combined (Seafarers + C&K, 3-6p),
strictly using player-visible public + own-private state:
- Tier 1 (Dynamic Regime Objective): ``base_dynamic``, ``seafarers_dynamic``, ``ck_dynamic``,
  ``combined_dynamic``
- Tier 2 (Dynamic + Learned StateValueMLP): ``base_dynamic_mlp``, ``seafarers_dynamic_mlp``
- Tier 3 (Multi-Action / Rollout Search over Dynamic + MLP): ``base_dynamic_search``,
  ``seafarers_dynamic_puct``, ``seafarers_dynamic_rollout``, ``seafarers_dynamic_search``,
  ``ck_dynamic_search``, ``combined_dynamic_search``
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dynamic_base import (
    DEFAULT_PRIOR_BASE,
    DynamicBasePolicy,
    DynamicBaseSearch,
    REGIME_NAMES_BASE,
    ZERO_THETA,
)
from .dynamic_ck import (
    DEFAULT_PRIOR_CK,
    DynamicCKBuilder,
    DynamicCKSearchV3,
    DynamicCKSmartSetup,
    REGIME_NAMES_CK,
    ZERO_THETA_CK,
    ck_dynamic_body,
    ck_dynamic_policy,
    shield_floor,
)
from .dynamic_seafarers import (
    DEFAULT_PRIOR_SEAFARERS,
    DynamicSeafarersBuilder,
    DynamicSeafarersPUCT,
    DynamicSeafarersRollout,
    REGIME_NAMES_SEAFARERS,
)
from .smart_setup import SmartSetup
from .state_value_mlp import STATE_FEATURE_NAMES, StateValueMLP, features_from_position, features_from_view

MODELS = Path(__file__).with_name("models")
BASE_DYNAMIC_PATH = MODELS / "dynamic-base-v1.json"
SEAFARERS_DYNAMIC_PATH = MODELS / "dynamic-seafarers-v1.json"
BASE_MLP_PATH = MODELS / "base-value-mlp-v1.npz"
SEAFARERS_MLP_PATH = MODELS / "seafarers-value-mlp-v1.npz"
BASE_SEARCH_PATH = MODELS / "dynamic-base-search-v1.json"
SEAFARERS_SEARCH_PATH = MODELS / "dynamic-seafarers-search-v1.json"
CK_DYNAMIC_PATH = MODELS / "dynamic-ck-v1.json"
COMBINED_DYNAMIC_PATH = MODELS / "dynamic-combined-v1.json"
CK_SEARCH_PATH = MODELS / "dynamic-ck-search-v1.json"
COMBINED_SEARCH_PATH = MODELS / "dynamic-combined-search-v1.json"

_MLP_CACHE: dict[Path, tuple[float, StateValueMLP | None]] = {}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _load_mlp(path: Path) -> StateValueMLP | None:
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    cached = _MLP_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    model = StateValueMLP.load(path)
    _MLP_CACHE[path] = (mtime, model)
    return model


def load_base_theta() -> tuple[float, ...]:
    data = _load_json(BASE_DYNAMIC_PATH)
    if data and "theta" in data:
        return tuple(float(x) for x in data["theta"])
    return DEFAULT_PRIOR_BASE


def load_seafarers_theta() -> tuple[float, ...]:
    data = _load_json(SEAFARERS_DYNAMIC_PATH)
    if data and "theta" in data:
        return tuple(float(x) for x in data["theta"])
    return DEFAULT_PRIOR_SEAFARERS


def load_ck_theta() -> tuple[float, ...]:
    data = _load_json(CK_DYNAMIC_PATH)
    if data and "theta" in data:
        return tuple(float(x) for x in data["theta"])
    return DEFAULT_PRIOR_CK


def load_combined_theta() -> tuple[float, ...]:
    data = _load_json(COMBINED_DYNAMIC_PATH)
    if data and "theta" in data:
        return tuple(float(x) for x in data["theta"])
    return DEFAULT_PRIOR_CK


# ---------- Base CATAN (3p & 4p) factories ----------

def base_dynamic(seed: int) -> DynamicBasePolicy:
    """Tier 1: State-conditional dynamic regime objective on Base CATAN."""
    return DynamicBasePolicy(seed, theta=load_base_theta())


def base_dynamic_mlp(seed: int, *, mlp_alpha: float | None = None) -> DynamicBasePolicy:
    """Tier 2: Tier-1 Base Dynamic Objective blended with calibrated Base StateValueMLP."""
    cfg = _load_json(BASE_SEARCH_PATH) or {}
    alpha = float(cfg.get("mlp_alpha", 0.25)) if mlp_alpha is None else float(mlp_alpha)
    mlp = _load_mlp(BASE_MLP_PATH) if alpha != 0.0 else None
    return DynamicBasePolicy(seed, theta=load_base_theta(), mlp_eval=mlp, mlp_alpha=alpha if mlp is not None else 0.0)


def base_dynamic_search(seed: int) -> DynamicBaseSearch:
    """Tier 3: Multi-step own-turn beam/tree combinatorial planner backed by Dynamic + MLP evaluator."""
    cfg = _load_json(BASE_SEARCH_PATH) or {}
    alpha = float(cfg.get("search_mlp_alpha", cfg.get("mlp_alpha", 0.0)))
    mlp = _load_mlp(BASE_MLP_PATH) if alpha != 0.0 else None
    policy = DynamicBasePolicy(seed, theta=load_base_theta(), mlp_eval=mlp, mlp_alpha=alpha if mlp is not None else 0.0)
    return DynamicBaseSearch(
        policy,
        beam_width=int(cfg.get("beam_width", 8)),
        max_depth=int(cfg.get("max_depth", 4)),
        margin=float(cfg.get("margin", 0.15)),
    )


# ---------- Seafarers (3p & 4p) factories ----------

def _seafarers_dynamic_body(seed: int, *, scenario: str | None = None, mlp_alpha: float = 0.0) -> DynamicSeafarersBuilder:
    mlp = _load_mlp(SEAFARERS_MLP_PATH) if mlp_alpha != 0.0 else None
    return DynamicSeafarersBuilder(
        seed,
        theta=load_seafarers_theta(),
        scenario=scenario,
        mlp_eval=mlp,
        mlp_alpha=mlp_alpha if mlp is not None else 0.0,
    )


def seafarers_dynamic(seed: int) -> SmartSetup:
    """Tier 1: SmartSetup + State-conditional dynamic regime objective on Seafarers."""
    return SmartSetup(_seafarers_dynamic_body(seed), seed, "seafarers-builder-random", mode="seafarers")


def seafarers_dynamic_mlp(seed: int, *, mlp_alpha: float | None = None) -> SmartSetup:
    """Tier 2: SmartSetup + Tier-1 Seafarers Dynamic Builder (with MLP hook)."""
    cfg = _load_json(SEAFARERS_SEARCH_PATH) or {}
    alpha = float(cfg.get("mlp_alpha", 0.25)) if mlp_alpha is None else float(mlp_alpha)
    return SmartSetup(_seafarers_dynamic_body(seed, mlp_alpha=alpha), seed, "seafarers-builder-random", mode="seafarers")


def seafarers_dynamic_puct(seed: int) -> SmartSetup:
    """Tier 3A: Own-turn PUCT combinatorial search backed by DynamicSeafarersBuilder + StateValueMLP."""
    cfg = _load_json(SEAFARERS_SEARCH_PATH) or {}
    puct_cfg = cfg.get("puct", {})
    alpha = float(puct_cfg.get("mlp_alpha", cfg.get("mlp_alpha", 0.0)))
    mlp = _load_mlp(SEAFARERS_MLP_PATH) if alpha != 0.0 else None
    search = DynamicSeafarersPUCT(
        seed,
        theta=load_seafarers_theta(),
        iterations=int(puct_cfg.get("iterations", 32)),
        depth=int(puct_cfg.get("depth", 4)),
        c_puct=float(puct_cfg.get("c_puct", 0.28)),
        mlp_eval=mlp,
        mlp_alpha=alpha if mlp is not None else 0.0,
    )
    return SmartSetup(search, seed, "seafarers-builder-random", mode="seafarers")


def seafarers_dynamic_rollout(seed: int) -> SmartSetup:
    """Tier 3B: Determinized cross-turn rollout search backed by DynamicSeafarersBuilder + StateValueMLP."""
    cfg = _load_json(SEAFARERS_SEARCH_PATH) or {}
    rcfg = cfg.get("rollout", {})
    alpha = float(rcfg.get("mlp_alpha", cfg.get("mlp_alpha", 0.0)))
    mlp = _load_mlp(SEAFARERS_MLP_PATH) if alpha != 0.0 else None
    search = DynamicSeafarersRollout(
        seed,
        theta=load_seafarers_theta(),
        top_k=int(rcfg.get("top_k", 4)),
        determinizations=int(rcfg.get("determinizations", 4)),
        horizon=int(rcfg.get("horizon", 2)),
        margin=float(rcfg.get("margin", 0.3)),
        time_budget_s=float(rcfg.get("time_budget_s", 1.2)),
        mlp_eval=mlp,
        mlp_alpha=alpha if mlp is not None else 0.0,
    )
    return SmartSetup(search, seed, "seafarers-builder-random", mode="seafarers")


def seafarers_dynamic_search(seed: int) -> SmartSetup:
    """Tier 3 Winner: dispatches to the validation-selected Seafarers search variant (PUCT or Rollout)."""
    cfg = _load_json(SEAFARERS_SEARCH_PATH) or {}
    variant = cfg.get("best_variant", "rollout")
    if variant == "puct":
        return seafarers_dynamic_puct(seed)
    return seafarers_dynamic_rollout(seed)


# ---------- Cities & Knights and Combined (3-6p) factories ----------

_CK_SEARCH_DEFAULTS = {"iterations": 32, "depth": 4, "c_puct": 0.28, "use_ck_value": True,
                       "ck_value_weight": 0.35, "search_margin": 0.0}
_COMBINED_SEARCH_DEFAULTS = {**_CK_SEARCH_DEFAULTS, "use_ck_value": False, "ck_value_weight": 0.0}


def _ck_search_options(path: Path, defaults: dict[str, Any]) -> dict[str, Any]:
    cfg = _load_json(path) or {}
    src = cfg.get("search") if isinstance(cfg.get("search"), dict) else cfg
    return {
        "iterations": int(src.get("iterations", defaults["iterations"])),
        "depth": int(src.get("depth", defaults["depth"])),
        "c_puct": float(src.get("c_puct", defaults["c_puct"])),
        "use_ck_value": bool(src.get("use_ck_value", defaults["use_ck_value"])),
        "ck_value_weight": float(src.get("ck_value_weight", defaults["ck_value_weight"])),
        "search_margin": float(src.get("search_margin", defaults["search_margin"])),
    }


def ck_dynamic(seed: int) -> DynamicCKSmartSetup:
    """Tier 1: SmartSetup(+Ore/Grain/Wool floor) + regime-modulated C&K Carbon Builder."""
    body = DynamicCKBuilder(seed, theta=load_ck_theta(), mode="ck")
    return DynamicCKSmartSetup(body, seed, "ck-builder", mode="ck", shield_weight=body.theta[6])


def ck_dynamic_search(seed: int) -> DynamicCKSmartSetup:
    """Tier 3: own-turn PUCT (``DynamicCKSearchV3``) over the dynamic C&K Builder with a ``V_ck`` leaf blend."""
    body = DynamicCKBuilder(seed, theta=load_ck_theta(), mode="ck")
    search = DynamicCKSearchV3(body, seed, **_ck_search_options(CK_SEARCH_PATH, _CK_SEARCH_DEFAULTS))
    return DynamicCKSmartSetup(search, seed, "ck-builder", mode="ck", shield_weight=body.theta[6])


def combined_dynamic(seed: int) -> DynamicCKSmartSetup:
    """Tier 1: SmartSetup(+floor) + regime-modulated Combined Carbon Builder (``combined_carbon`` islands)."""
    body = DynamicCKBuilder(seed, theta=load_combined_theta(), mode="combined")
    return DynamicCKSmartSetup(body, seed, "combined-builder-random", mode="combined", shield_weight=body.theta[6])


def combined_dynamic_search(seed: int) -> DynamicCKSmartSetup:
    """Tier 3: ``DynamicCKSearchV3`` over the dynamic Combined Builder (``V_ck`` off by default)."""
    body = DynamicCKBuilder(seed, theta=load_combined_theta(), mode="combined")
    search = DynamicCKSearchV3(body, seed, **_ck_search_options(COMBINED_SEARCH_PATH, _COMBINED_SEARCH_DEFAULTS))
    return DynamicCKSmartSetup(search, seed, "combined-builder-random", mode="combined", shield_weight=body.theta[6])


__all__ = [
    "BASE_DYNAMIC_PATH",
    "BASE_MLP_PATH",
    "BASE_SEARCH_PATH",
    "CK_DYNAMIC_PATH",
    "CK_SEARCH_PATH",
    "COMBINED_DYNAMIC_PATH",
    "COMBINED_SEARCH_PATH",
    "DEFAULT_PRIOR_CK",
    "DEFAULT_PRIOR_BASE",
    "DEFAULT_PRIOR_SEAFARERS",
    "DynamicBasePolicy",
    "DynamicBaseSearch",
    "DynamicCKBuilder",
    "DynamicCKSearchV3",
    "DynamicCKSmartSetup",
    "DynamicSeafarersBuilder",
    "DynamicSeafarersPUCT",
    "DynamicSeafarersRollout",
    "REGIME_NAMES_BASE",
    "REGIME_NAMES_CK",
    "REGIME_NAMES_SEAFARERS",
    "SEAFARERS_DYNAMIC_PATH",
    "SEAFARERS_MLP_PATH",
    "SEAFARERS_SEARCH_PATH",
    "STATE_FEATURE_NAMES",
    "StateValueMLP",
    "ZERO_THETA",
    "ZERO_THETA_CK",
    "base_dynamic",
    "base_dynamic_mlp",
    "base_dynamic_search",
    "ck_dynamic",
    "ck_dynamic_body",
    "ck_dynamic_policy",
    "ck_dynamic_search",
    "combined_dynamic",
    "combined_dynamic_search",
    "features_from_position",
    "features_from_view",
    "load_base_theta",
    "load_ck_theta",
    "load_combined_theta",
    "load_seafarers_theta",
    "seafarers_dynamic",
    "seafarers_dynamic_mlp",
    "seafarers_dynamic_puct",
    "seafarers_dynamic_rollout",
    "seafarers_dynamic_search",
    "shield_floor",
]
