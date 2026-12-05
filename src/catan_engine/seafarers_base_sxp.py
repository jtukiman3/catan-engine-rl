"""Seafarers + Base setup x play cells for Studies F1-F3 (docs/benchmarks/seafarers-base-sxp-2026-12-05.md).

Every cell is ``SetupComposite(setup source S, play source P)`` (``setup_play_factorial``): decisions before the
first normal turn go to S, everything else to P, so setup choices depend only on S and play only on P. A cell whose
S and P are one existing bot is that bot (one instance). Cell factories are
``catan_engine.seafarers_base_sxp:<mode>_<S>__<P>``.

New Shores (``sxpns``, Seafarers-only rooms): S in
  - ``generic``   = the Seafarers room Builder's own setup, no learned setup (``setup_play_factorial._ns_room``);
  - ``v1_myopic`` = LearnedSetup 'seafarers-builder-random' over the room Builder (the room bot's setup);
  - ``v1_snake``  = SeaSnakeSetup with the v1 weights (turn-around pair + 1-ply snake lookahead);
  - ``v2_myopic`` = SeaSnakeSetup with 'seafarers-builder-v2', the LearnedSetup decision rule;
  - ``v2_snake``  = SeaSnakeSetup with 'seafarers-builder-v2' + lookahead;
  every S places its setup routes / ships with the room Builder. P in {``room`` = the Seafarers room Builder,
  ``mcts`` = SearchPolicy}.

Base (``sxpbase``): S in {``v1_myopic`` = ``learned_base_builder`` ('base-builder' LearnedSetup over
port_route_tuned), ``v1_snake`` = ``initial_placement_snake.base_v1_snake`` (SnakeSetup, same weights, routes by
port_route_tuned)}; P in {``tuned`` = port_route_tuned, ``mcts`` = SearchPolicy, ``classic`` = the default-weight
ExpansionBuilder (the Builder SearchPolicy falls back to; neither tuned nor search)}.

Importing this module registers the two designs in ``setup_play_factorial.DESIGNS`` (the factorial analysis
imports a cell's module before parsing its name). ``setup_play_factorial`` itself is not edited, so the Dec 3 cells
keep their policy hashes.
"""
from __future__ import annotations

from typing import Any

from .setup_play_factorial import (DESIGNS, SetupComposite, _generic_builder, _learned_base, _make_factory,
                                   _ns_room, _ns_room_learned, _port_route_tuned, _search, cell_name)

SEA_V1 = "seafarers-builder-random"
SEA_V2 = "seafarers-builder-v2"


def _sea_snake(weights: str, lookahead: bool):
    def source(seed: int):
        from .initial_placement_seafarers_v2 import SeaSnakeSetup
        return SeaSnakeSetup(_ns_room(seed), seed, weights, mode="seafarers", lookahead=lookahead)
    source.__name__ = f"sea_{'snake' if lookahead else 'myopic'}_{weights}"
    return source


ns_v1_snake = _sea_snake(SEA_V1, True)
ns_v2_myopic = _sea_snake(SEA_V2, False)
ns_v2_snake = _sea_snake(SEA_V2, True)


def base_v1_snake(seed: int):
    from .initial_placement_snake import base_v1_snake as factory
    return factory(seed)


SXP_DESIGNS: dict[str, dict[str, Any]] = {
    "sxpns": {
        "game_mode": "seafarers",
        "setup": {"generic": _ns_room, "v1_myopic": _ns_room_learned, "v1_snake": ns_v1_snake,
                  "v2_myopic": ns_v2_myopic, "v2_snake": ns_v2_snake},
        "play": {"room": _ns_room, "mcts": _search},
        "native": {("generic", "room"): _ns_room, ("v1_myopic", "room"): _ns_room_learned,
                   ("v1_snake", "room"): ns_v1_snake, ("v2_myopic", "room"): ns_v2_myopic,
                   ("v2_snake", "room"): ns_v2_snake},
    },
    "sxpbase": {
        "game_mode": "base",
        "setup": {"v1_myopic": _learned_base, "v1_snake": base_v1_snake},
        "play": {"tuned": _port_route_tuned, "mcts": _search, "classic": _generic_builder},
        "native": {("v1_myopic", "tuned"): _learned_base, ("v1_snake", "tuned"): base_v1_snake},
    },
}
DESIGNS.update(SXP_DESIGNS)  # idempotent (a reload re-registers the same names)

FACTORIES = {}
for _mode, _design in SXP_DESIGNS.items():
    for _s in _design["setup"]:
        for _p in _design["play"]:
            FACTORIES[cell_name(_mode, _s, _p)] = _make_factory(_mode, _s, _p)
globals().update(FACTORIES)

__all__ = ["SXP_DESIGNS", "FACTORIES", "SetupComposite", *FACTORIES]
