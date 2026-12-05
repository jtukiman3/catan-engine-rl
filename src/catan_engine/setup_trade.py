"""Spec factories for the setup v2 x trading studies (E1-E4, docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md).

Base: each frozen / new Base setup arm wrapped in ``trader.TradeWrapper`` with the default
``TurnsToBuildNegotiator`` (unchanged Base trading). C&K trading factories live in ``ck_trader``.
"""
from __future__ import annotations

from .trader import TradeWrapper, TurnsToBuildNegotiator


def _base_trade(policy) -> TradeWrapper:
    return TradeWrapper(policy, TurnsToBuildNegotiator())


def base_generic__tuned__trade(seed: int) -> TradeWrapper:
    from .setup_play_factorial import base_generic__tuned
    return _base_trade(base_generic__tuned(seed))


def port_route_tuned__trade(seed: int) -> TradeWrapper:
    from .builder_params import port_route_tuned
    return _base_trade(port_route_tuned(seed))


def base_v1_snake__trade(seed: int) -> TradeWrapper:
    from .initial_placement_snake import base_v1_snake
    return _base_trade(base_v1_snake(seed))


def base_v2_snake__trade(seed: int) -> TradeWrapper:
    from .initial_placement_base_v2 import base_v2_snake
    return _base_trade(base_v2_snake(seed))
