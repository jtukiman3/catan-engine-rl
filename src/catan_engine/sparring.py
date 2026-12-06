"""Heterogeneous archetype sparring policies for multi-ecology evaluation (domestic_trade=False or True).

Why: Evaluating candidates strictly in 2v2 mirror-family self-play ([Cand, Base, Cand, Base]) can overfit
to a single opponent style and hide setup crowding or C&K barbarian free-riding. These deterministic,
seeded policy factories instantiate distinct strategic archetypes across Base, Seafarers, and C&K.
"""
from __future__ import annotations

from pathlib import Path

from .builder_params import ParamBuildPolicy, tuned_fixed
from .expansion_builder import EXPLORE_WEIGHT, ExpansionBuilder
from .initial_placement_learned import LearnedSetup

MODELS = Path(__file__).with_name("models")


# ---------- Cities & Knights archetypes ----------

def ck_metro_rusher(seed: int):
    """Aggressive commodity/improvement & city builder that skimps on redundant knight defense."""
    data_path = MODELS / "builder-cities_knights.json"
    base = ExpansionBuilder.load(
        data_path, seed,
        choice_policy="need", city_loss_policy="production", progress_discard_policy="rank",
        hand_risk=0.8, knight_policy="chase", monopoly_policy="holdings",
    )
    base.weights = {
        **base.weights,
        "city": base.weights["city"] * 1.25,
        "improvement": base.weights["improvement"] * 1.45,
        "defense": base.weights["defense"] * 0.75,
        "port": base.weights["production"] * 0.6,
    }
    return LearnedSetup(base, seed, "ck-builder", mode="ck")


def ck_knight_punisher(seed: int):
    """Heavy knight/defense & robber-chasing archetype that contests Defender of Catan and punishes greedy cities."""
    data_path = MODELS / "builder-cities_knights.json"
    base = ExpansionBuilder.load(
        data_path, seed,
        choice_policy="need", city_loss_policy="production", progress_discard_policy="rank",
        hand_risk=1.2, knight_policy="chase_activate", monopoly_policy="holdings",
    )
    base.weights = {
        **base.weights,
        "defense": base.weights["defense"] * 1.45,
        "card": base.weights["card"] * 1.2,
        "settlement": base.weights["settlement"] * 1.1,
    }
    return LearnedSetup(base, seed, "ck-builder", mode="ck")


def ck_expander(seed: int):
    """Board-expansion & port-focused C&K archetype (marginal routes + port awareness)."""
    data_path = MODELS / "builder-cities_knights.json"
    base = ExpansionBuilder.load(
        data_path, seed,
        route_policy="marginal", port_routes=True,
        choice_policy="need", city_loss_policy="production", progress_discard_policy="rank",
        hand_risk=1.0, knight_policy="chase", monopoly_policy="holdings",
    )
    base.weights = {
        **base.weights,
        "settlement": base.weights["settlement"] * 1.25,
        "route": base.weights["route"] * 1.2,
        "port": base.weights["production"],
    }
    return LearnedSetup(base, seed, "ck-builder", mode="ck")


# ---------- Seafarers archetypes ----------

def seafarers_home_city_rusher(seed: int):
    """Prioritizes rapid home-island cities and development cards over distant shipping."""
    base = ExpansionBuilder.load(
        MODELS / "builder-seafarers.json", seed,
        route_policy="marginal", explore_weight=1.0, island_regions="scenario",
        choice_policy="need",
    )
    base.weights = {
        **base.weights,
        "city": base.weights["city"] * 1.35,
        "card": base.weights["card"] * 1.25,
        "island": base.weights["island"] * 0.65,
        "port": base.weights["production"] * 0.8,
    }
    return LearnedSetup(base, seed, "seafarers-builder-random", mode="seafarers")


def seafarers_island_racer(seed: int):
    """Aggressive explorer and foreign-island settler."""
    base = ExpansionBuilder.load(
        MODELS / "builder-seafarers.json", seed,
        route_policy="marginal", explore_weight=EXPLORE_WEIGHT * 1.6, island_regions="scenario",
        choice_policy="need",
    )
    base.weights = {
        **base.weights,
        "island": base.weights["island"] * 1.35,
        "settlement": base.weights["settlement"] * 1.15,
        "route": base.weights["route"] * 1.2,
    }
    return LearnedSetup(base, seed, "seafarers-builder-random", mode="seafarers")


# ---------- Base archetypes ----------

def base_city_dev_rusher(seed: int) -> ParamBuildPolicy:
    """OWS (Ore-Wheat-Sheep) city + Largest Army rusher."""
    p = tuned_fixed(seed)
    w = dict(p.early)
    w["city"] = w["city"] * 1.35
    w["development"] = w["development"] * 1.35
    w["knight"] = w["knight"] * 1.35
    w["road"] = w["road"] * 0.70
    return ParamBuildPolicy(seed, weights=w)


def base_road_port_expander(seed: int) -> ParamBuildPolicy:
    """Road + settlement + harbor expansionist."""
    from .builder_params import port_route_tuned
    p = port_route_tuned(seed)
    w = dict(p.early)
    w["settlement"] = w["settlement"] * 1.25
    w["expansion"] = w["expansion"] * 1.35
    w["road"] = w["road"] * 1.40
    w["port"] = w["port"] * 1.20
    return ParamBuildPolicy(seed, weights=w, port_routes=True)
