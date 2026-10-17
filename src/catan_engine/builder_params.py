"""Research-only parametrized Base Builder (weights from JSON, optional phase schedule).

``BuildPolicy.value`` (builder.py) is a fixed linear score. This module exposes
its ten non-VP coefficients (VP stays 20) so they can be tuned and benchmarked
without touching the default Builder: ``builder`` and every playable path keep
using ``builder.BuildPolicy``. With the default weights, ``ParamBuildPolicy``
computes bit-identical values in the same order, so it plays identically.

A weights file (JSON) is either fixed::

    {"format": "builder-weights-v1", "name": "...", "weights": {NAME: value, ...}}

or phased::

    {"format": "builder-weights-v1", "name": "...", "progress": "lead-vp-v1",
     "early": {NAME: value, ...}, "late": {NAME: value, ...}}

Phased weights are ``early + p * (late - early)``. The progress ``p`` is fixed
once per decision from the observation being decided on (never from a
candidate afterstate), so every candidate action of one decision is scored
with the same weights. ``lead-vp-v1``: ``m`` = the highest score at the table,
where the own score includes the player's own hidden VP cards and opponents'
scores are public (buildings and awards); ``p = clamp((m - 2) / (target - 3),
0, 1)``: 0 through setup and at the start of the main game (everyone has 2),
1 once someone is one point from winning. No hidden information is used.

Factories for experiment lineups (``module:factory``; specs take no
arguments, so each bundled weights file gets its own name): ``default_params``
(default weights through this class: a parametrization identity check),
``prior_3p`` / ``prior_4p`` (the 2026-10-05 player-count tuning),
``tuned_fixed`` / ``tuned_phased`` (docs/benchmarks/builder-tuning-2026-10-06.md)
``port_aware`` (default weights plus a port term, see below), ``port_route``
(``port_aware`` plus port value on expansion-site targets) and
``port_route_tuned`` (``port_route``'s port terms on the ``tuned_fixed`` weights).

Optional weights (``OPTIONAL_WEIGHTS``) may be named in addition to the ten
required ones and default to 0. ``port`` multiplies the ``port_gain`` feature
(extra cards per roll from the seat's port rates on its own income, same units
as ``income_total``) and, unless ``port_routes=False``, adds each expansion
site's marginal port gain to its pips in ``expansion_quality``
(``Position.port_expansion_quality`` with ratio ``port / income``). A zero
optional weight adds no term at all, so every
existing weights file and policy plays exactly as before.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .builder import BuildPolicy
from .builder_features import Position

FORMAT = "builder-weights-v1"
PROGRESS = "lead-vp-v1"
WEIGHT_NAMES = ("income", "variety", "expansion", "road", "knight", "development",
                "hand", "discard", "city", "settlement")
# Exactly the literals in BuildPolicy.value; signs are fixed by value() below.
DEFAULT_WEIGHTS = {"income": 8.0, "variety": 2.0, "expansion": .08, "road": .3, "knight": .7,
                   "development": .6, "hand": .1, "discard": .25, "city": .25, "settlement": .35}
# Optional terms: may be omitted (then 0, and the term is skipped entirely).
OPTIONAL_WEIGHTS = {"port": 0.0}
WEIGHTS_DIR = Path(__file__).resolve().parent / "builder_weights"


def _checked(weights: Any, label: str) -> dict[str, float]:
    if not isinstance(weights, dict) or not set(WEIGHT_NAMES) <= set(weights) \
            or not set(weights) <= set(WEIGHT_NAMES) | set(OPTIONAL_WEIGHTS):
        raise ValueError(f"{label}: weights must name exactly {', '.join(WEIGHT_NAMES)}"
                         f" (optionally also {', '.join(OPTIONAL_WEIGHTS)})")
    result = {}
    for name in (*WEIGHT_NAMES, *OPTIONAL_WEIGHTS):
        value = weights.get(name, OPTIONAL_WEIGHTS.get(name))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value == value \
                or value in (float("inf"), float("-inf")) or value < 0:
            raise ValueError(f"{label}: weight {name} must be a finite number >= 0")
        result[name] = float(value)
    return result


def progress(position: Position) -> float:
    """``lead-vp-v1`` game progress in [0, 1] from a decision's own position (public + own cards)."""
    lead = max(position.scores())
    return min(1.0, max(0.0, (lead - 2) / (position.target - 3)))


class ParamBuildPolicy(BuildPolicy):
    """The Builder with its value coefficients as data; tactics and plans unchanged."""

    def __init__(self, seed, weights=None, late=None, model=None, port_routes=True):
        super().__init__(seed, model)
        # With a nonzero ``port`` weight, also value expansion sites by their port
        # gain (Position.port_expansion_quality). False keeps the rung-1 arm
        # (port_aware: the port_gain term only).
        self.port_routes = port_routes
        self.early = _checked(dict(DEFAULT_WEIGHTS) if weights is None else weights, "weights")
        self.late = None if late is None else _checked(late, "late")
        self.active = self.early
        self.last_progress = None

    def choose_action(self, observation):
        if self.late is not None:
            p = progress(Position.from_observation(observation))
            self.last_progress = p
            self.active = {k: self.early[k] + p * (self.late[k] - self.early[k]) for k in self.early}
        return super().choose_action(observation)

    def value(self, position):
        # Same terms, order and evaluation as BuildPolicy.value, coefficients from self.active.
        f, w = position.feature_values(), self.active
        if f['vp'] >= position.target:
            return 10000.0
        total = (20 * f['vp'] + w['income'] * f['income_total'] + w['variety'] * f['income_variety']
                + w['expansion'] * f['expansion_quality'] + w['road'] * min(f['route_length'], 4)
                + w['knight'] * min(f['knights'], 3) + w['development'] * f['development_cards']
                + w['hand'] * f['hand_size'] - w['discard'] * f['discard_risk']
                - w['city'] * f['afford_city'] * (not f['dead_city'])
                - w['settlement'] * f['afford_settlement'] * (not f['dead_settlement']))
        port = w.get('port', 0.0)
        # Skipped at 0 so default-weight values stay bit-identical to BuildPolicy.value.
        if not port:
            return total
        total += port * f['port_gain']
        if self.port_routes and w['income']:
            # Route targets: expansion sites also count their port gain, scaled
            # so a converted card = a produced card when port == income.
            total += w['expansion'] * (position.port_expansion_quality(port / w['income']) - f['expansion_quality'])
        return total


def parse_weights(data: Any, label: str = "weights file") -> dict[str, Any]:
    """Validate a weights document; returns ``{"name", "early", "late"}`` (late None when fixed)."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{label}: expected format {FORMAT!r}")
    fixed, phased = "weights" in data, "early" in data or "late" in data
    if fixed == phased:
        raise ValueError(f"{label}: give either 'weights' or both 'early' and 'late'")
    if fixed:
        return {"name": data.get("name"), "early": _checked(data["weights"], label), "late": None}
    if data.get("progress") != PROGRESS:
        raise ValueError(f"{label}: phased weights need progress {PROGRESS!r}")
    return {"name": data.get("name"), "early": _checked(data.get("early"), f"{label} early"),
            "late": _checked(data.get("late"), f"{label} late")}


def load_weights(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return parse_weights(json.loads(path.read_text()), str(path))


def factory_for(data: dict[str, Any]):
    """A ``factory(seed)`` for a parsed weights document."""
    early, late = data["early"], data["late"]

    def factory(seed):
        return ParamBuildPolicy(seed, early, late)
    return factory


def from_file(path: str | Path):
    return factory_for(load_weights(path))


def default_params(seed):
    return ParamBuildPolicy(seed)


def port_aware(seed):
    """Rung 1: default weights plus ``port`` = the income weight on ``port_gain`` only (a port-converted card =
    a produced card); expansion sites are not valued by their ports."""
    return ParamBuildPolicy(seed, {**DEFAULT_WEIGHTS, "port": DEFAULT_WEIGHTS["income"]}, port_routes=False)


def port_route(seed):
    """Arm A: ``port_aware`` plus port value on expansion sites (``expansion_quality`` targets), so the Builder
    plans roads toward port sites."""
    return ParamBuildPolicy(seed, {**DEFAULT_WEIGHTS, "port": DEFAULT_WEIGHTS["income"]})


# Bundled checkpoints: factory name -> file in builder_weights/. Loaded at
# construction so the experiments policy probe records the file it read.
BUNDLED = {"prior_3p": "prior-3p-20261005.json", "prior_4p": "prior-4p-20261005.json",
           "tuned_fixed": "tuned-fixed-20261006.json", "tuned_phased": "tuned-phased-20261006.json"}


def bundled(name: str):
    return from_file(WEIGHTS_DIR / BUNDLED[name])


def prior_3p(seed):
    return bundled("prior_3p")(seed)


def prior_4p(seed):
    return bundled("prior_4p")(seed)


def tuned_fixed(seed):
    """CMA-ES fixed-weight winner of the 2026-10-06 study (validation-selected)."""
    return bundled("tuned_fixed")(seed)


def port_route_tuned(seed, port_scale=1.0):
    """``port_route`` on the ``tuned_fixed`` weights: ``port`` = the tuned income weight (times ``port_scale``),
    on ``port_gain`` and on expansion-site targets. ``port_scale=0`` plays exactly like ``tuned_fixed``."""
    data = load_weights(WEIGHTS_DIR / BUNDLED["tuned_fixed"])
    if data["late"] is not None:
        raise ValueError("port_route_tuned needs fixed tuned weights")
    weights = data["early"]
    return ParamBuildPolicy(seed, {**weights, "port": port_scale * weights["income"]})


def tuned_phased(seed):
    """CMA-ES phased (early/late) winner of the 2026-10-06 study (validation-selected)."""
    return bundled("tuned_phased")(seed)
