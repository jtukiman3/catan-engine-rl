"""Curated, versioned bot catalog for human testing, room play, and agent benchmarks.

Every entry has an explicit version (``v1`` frozen baseline or ``v2`` Setup-v2 / SnakeSetup / C&K-trader
upgrade) and is directly callable as an experiment spec factory ``catan_engine.bot_catalog:<id>``.

Design goal: a small, high-signal menu (2-4 options per mode) rather than every historical ablation.
Frozen v1 bots are never mutated; v2 options wrap new setup/trading modules while keeping all v1 policy
hashes bit-for-bit identical.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

CATALOG_VERSION = "2026-12-06.1"


@dataclass(frozen=True)
class BotSpec:
    id: str
    version: str
    label: str
    mode: str  # "base" | "ck" | "seafarers"
    setup: str
    play: str
    trading: bool
    recommended: bool
    summary: str
    benchmark: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ factories (v1 frozen & v2 champions)

def base_v1_tuned(seed: int):
    """Frozen Base v1 champion (port_route_tuned; best default when bots trade heavily)."""
    from .builder_params import port_route_tuned
    return port_route_tuned(seed)


def base_v2_snake(seed: int):
    """Base v2 champion (no-trade): base-builder-v2 + SnakeSetup + port_route_tuned (+30/+37 Elo no-trade)."""
    from .initial_placement_base_v2 import base_v2_snake as _factory
    return _factory(seed)


def base_v2_snake_trader(seed: int):
    """Base v2 + domestic trading: base_v2_snake wrapped with TurnsToBuildNegotiator."""
    from .setup_trade import base_v2_snake__trade
    return base_v2_snake__trade(seed)


def ck_v1_room(seed: int):
    """Frozen C&K v1 room Builder (ck_room_builder_full, myopic v1 setup, no player trades)."""
    from .builder_models import ck_room_builder_full
    return ck_room_builder_full(seed)


def ck_v2_snake(seed: int):
    """C&K v2 champion (no-trade): ck-builder-v2 + SnakeSetup + ck_room_builder_full (+36/+55 Elo)."""
    from .initial_placement_snake import ck_v2_snake as _factory
    return _factory(seed)


def ck_v2_snake_trader(seed: int):
    """C&K v2 champion (with trade): ck_v2_snake + CKNegotiator (+28/+44 Elo all-trade, 6.8 trades/game)."""
    from .ck_trader import ck_v2_snake__trade
    return ck_v2_snake__trade(seed)


def ck_v2_mcts(seed: int):
    """C&K v2 MCTS: ck-builder-v2 + SnakeSetup + SearchPolicy (+61 Elo over v1 room MCTS)."""
    from .initial_placement_snake import ck_v2_snake_mcts
    return ck_v2_snake_mcts(seed)


def seafarers_v1_room(seed: int):
    """Frozen Seafarers v1 room Builder (seafarers-builder-random myopic setup)."""
    from .setup_play_factorial import _ns_room_learned
    return _ns_room_learned(seed)


def seafarers_v2_snake(seed: int):
    """Seafarers v2 champion: seafarers-builder-v2 + SeaSnakeSetup + room Builder (+58 Elo, 58% island reach)."""
    from .seafarers_base_sxp import ns_v2_snake
    return ns_v2_snake(seed)


def seafarers_v2_mcts(seed: int):
    """Seafarers v2 MCTS: seafarers-builder-v2 + SeaSnakeSetup + SearchPolicy."""
    from .seafarers_base_sxp import sxpns_v2_snake__mcts
    return sxpns_v2_snake__mcts(seed)


# ------------------------------------------------------------------ curated catalog metadata

BOT_SPECS: tuple[BotSpec, ...] = (
    BotSpec(
        id="base_v1_tuned",
        version="v1",
        label="Base Builder v1 (Tuned)",
        mode="base",
        setup="port_route_tuned",
        play="port_route_tuned",
        trading=False,
        recommended=True,
        summary="Frozen Base room Builder; recommended when bots trade heavily.",
        benchmark="docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md",
    ),
    BotSpec(
        id="base_v2_snake",
        version="v2",
        label="Base Builder v2 (Snake)",
        mode="base",
        setup="base-builder-v2 + SnakeSetup",
        play="port_route_tuned",
        trading=False,
        recommended=True,
        summary="+30 Elo (4p) / +37 Elo (3p) no-trade; fixes Seat-3 turnaround collapse.",
        benchmark="docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md",
    ),
    BotSpec(
        id="base_v2_snake_trader",
        version="v2",
        label="Base Builder v2 + Trader",
        mode="base",
        setup="base-builder-v2 + SnakeSetup",
        play="port_route_tuned",
        trading=True,
        recommended=False,
        summary="Base Builder v2 wrapped with TurnsToBuildNegotiator for domestic trading.",
        benchmark="docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md",
    ),
    BotSpec(
        id="ck_v1_room",
        version="v1",
        label="C&K Builder v1 (Room)",
        mode="ck",
        setup="ck-builder (myopic)",
        play="ck_room_builder_full",
        trading=False,
        recommended=False,
        summary="Frozen C&K v1 room Builder baseline (0 player trades, 38.6% Attack #1 city loss).",
        benchmark="docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.md",
    ),
    BotSpec(
        id="ck_v2_snake",
        version="v2",
        label="C&K Builder v2 (Snake)",
        mode="ck",
        setup="ck-builder-v2 + SnakeSetup",
        play="ck_room_builder_full",
        trading=False,
        recommended=True,
        summary="+36 Elo (4p) / +55 Elo (3p); cuts Attack #1 city loss 38.6% -> 25.6%.",
        benchmark="docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.md",
    ),
    BotSpec(
        id="ck_v2_snake_trader",
        version="v2",
        label="C&K Builder v2 + Trader",
        mode="ck",
        setup="ck-builder-v2 + SnakeSetup",
        play="ck_room_builder_full",
        trading=True,
        recommended=True,
        summary="+28 Elo (4p) / +44 Elo (3p) at all-trading tables; 6.8 trades/game, 22.6% A1 loss.",
        benchmark="docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md",
    ),
    BotSpec(
        id="ck_v2_mcts",
        version="v2",
        label="C&K MCTS v2 (Snake)",
        mode="ck",
        setup="ck-builder-v2 + SnakeSetup",
        play="SearchPolicy (MCTS)",
        trading=False,
        recommended=False,
        summary="+61 Elo over v1 C&K room MCTS; transfers setup v2 additively to search.",
        benchmark="docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.md",
    ),
    BotSpec(
        id="seafarers_v1_room",
        version="v1",
        label="Seafarers Builder v1 (Room)",
        mode="seafarers",
        setup="seafarers-builder-random (myopic)",
        play="seafarers_room_builder",
        trading=False,
        recommended=False,
        summary="Frozen Seafarers v1 room Builder baseline (47.1% foreign-island reach).",
        benchmark="docs/benchmarks/seafarers-base-sxp-2026-12-05.md",
    ),
    BotSpec(
        id="seafarers_v2_snake",
        version="v2",
        label="Seafarers Builder v2 (Snake)",
        mode="seafarers",
        setup="seafarers-builder-v2 + SeaSnakeSetup",
        play="seafarers_room_builder",
        trading=False,
        recommended=True,
        summary="+58 Elo over v1 room Builder; 58.1% foreign-island reach, 1.7 rounds earlier 1st ship.",
        benchmark="docs/benchmarks/seafarers-base-sxp-2026-12-05.md",
    ),
    BotSpec(
        id="seafarers_v2_mcts",
        version="v2",
        label="Seafarers MCTS v2 (Snake)",
        mode="seafarers",
        setup="seafarers-builder-v2 + SeaSnakeSetup",
        play="SearchPolicy (MCTS)",
        trading=False,
        recommended=False,
        summary="Seafarers v2 setup paired with MCTS search (+100 Elo over generic setup).",
        benchmark="docs/benchmarks/seafarers-base-sxp-2026-12-05.md",
    ),
)

BOT_FACTORIES: dict[str, Callable[[int], Any]] = {
    "base_v1_tuned": base_v1_tuned,
    "base_v2_snake": base_v2_snake,
    "base_v2_snake_trader": base_v2_snake_trader,
    "ck_v1_room": ck_v1_room,
    "ck_v2_snake": ck_v2_snake,
    "ck_v2_snake_trader": ck_v2_snake_trader,
    "ck_v2_mcts": ck_v2_mcts,
    "seafarers_v1_room": seafarers_v1_room,
    "seafarers_v2_snake": seafarers_v2_snake,
    "seafarers_v2_mcts": seafarers_v2_mcts,
}

_SPECS_BY_ID: dict[str, BotSpec] = {spec.id: spec for spec in BOT_SPECS}


def list_bots(*, mode: str | None = None, version: str | None = None) -> list[BotSpec]:
    """Return the curated catalog entries, optionally filtered by mode ('base'|'ck'|'seafarers') or version."""
    out = list(BOT_SPECS)
    if mode is not None:
        if mode not in ("base", "ck", "seafarers"):
            raise ValueError(f"mode must be 'base', 'ck', or 'seafarers', got {mode!r}")
        out = [s for s in out if s.mode == mode]
    if version is not None:
        out = [s for s in out if s.version == version]
    return out


def get_bot_spec(bot_id: str) -> BotSpec:
    """Look up metadata for a versioned catalog bot."""
    if bot_id not in _SPECS_BY_ID:
        raise ValueError(f"unknown catalog bot {bot_id!r}; choose from {', '.join(_SPECS_BY_ID)}")
    return _SPECS_BY_ID[bot_id]


def make_bot(bot_id: str, seed: int = 0):
    """Instantiate a catalog bot by its versioned ID."""
    if bot_id not in BOT_FACTORIES:
        raise ValueError(f"unknown catalog bot {bot_id!r}; choose from {', '.join(BOT_FACTORIES)}")
    return BOT_FACTORIES[bot_id](seed)


def best_bot_id(mode: str, *, trading: bool = False) -> str:
    """Return the empirically strongest versioned bot ID for a mode and trading setting."""
    if mode == "ck":
        return "ck_v2_snake_trader" if trading else "ck_v2_snake"
    if mode == "seafarers":
        return "seafarers_v2_snake"
    if mode == "base":
        return "base_v2_snake_trader" if trading else "base_v2_snake"
    raise ValueError(f"mode must be 'base', 'ck', or 'seafarers', got {mode!r}")


def best_bot(mode: str, *, trading: bool = False, seed: int = 0):
    """Instantiate the empirically strongest versioned bot for ``mode``."""
    return make_bot(best_bot_id(mode, trading=trading), seed=seed)


# ------------------------------------------------------------------ live room server integration

V2_ROOM_KINDS = ("builder-v2", "builder-v2-trader")


def playable_v2_bot(kind: str, scenario: str, expansions: list[str] | tuple[str, ...], seed: int):
    """Construct the room ``builder-v2`` or ``builder-v2-trader`` policy for any 3-4p room configuration.

    - Base (no expansions): ``base_v2_snake`` (+ ``TurnsToBuildNegotiator`` for ``builder-v2-trader``)
    - Base + C&K: ``ck_v2_snake`` (+ ``CKNegotiator`` for ``builder-v2-trader``)
    - Seafarers-only (5 learned-setup maps): ``seafarers-builder-v2`` + ``SeaSnakeSetup`` over the room Builder
      (+ ``TurnsToBuildNegotiator`` for ``builder-v2-trader``)
    - Combined / Greater Catan: falls back cleanly to ``playable_builder`` (plus trader if requested).
    """
    if kind not in V2_ROOM_KINDS:
        raise ValueError(f"unknown v2 room kind {kind!r}; expected one of {V2_ROOM_KINDS}")
    trading = kind == "builder-v2-trader"
    exps = list(expansions or [])

    if scenario == "base" and not exps:
        return base_v2_snake_trader(seed) if trading else base_v2_snake(seed)

    if scenario == "base" and exps == ["cities_knights"]:
        return ck_v2_snake_trader(seed) if trading else ck_v2_snake(seed)

    from .builder_models import SEAFARERS_LEARNED_SETUP_MAPS, playable_builder
    if "cities_knights" not in exps and scenario in SEAFARERS_LEARNED_SETUP_MAPS:
        from .initial_placement_seafarers_v2 import SeaSnakeSetup
        base_room = playable_builder(scenario, exps, seed, learned_setup=False)
        policy = SeaSnakeSetup(base_room, seed, "seafarers-builder-v2", mode="seafarers", lookahead=True)
    else:
        policy = playable_builder(scenario, exps, seed)

    if trading:
        raise ValueError(f"builder-v2-trader supports Base and Base + C&K only (got scenario={scenario!r}, expansions={exps!r})")
    return policy


__all__ = [
    "CATALOG_VERSION",
    "BOT_SPECS",
    "BOT_FACTORIES",
    "V2_ROOM_KINDS",
    "BotSpec",
    "list_bots",
    "get_bot_spec",
    "make_bot",
    "best_bot_id",
    "best_bot",
    "playable_v2_bot",
    *BOT_FACTORIES,
]
