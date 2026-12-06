"""Tests for the curated, versioned bot catalog and room builder-v2 / builder-v2-trader options."""
from __future__ import annotations

import pytest

from catan_engine import bot_catalog
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import BOT_LABELS, BOT_POLICIES, Room


def test_catalog_metadata_and_versioning():
    assert bot_catalog.CATALOG_VERSION
    specs = bot_catalog.list_bots()
    assert len(specs) == len(bot_catalog.BOT_FACTORIES)
    assert len(specs) <= 12  # curated menu, not bloated
    for spec in specs:
        assert spec.version in ("v1", "v2")
        assert spec.mode in ("base", "ck", "seafarers")
        assert spec.id in bot_catalog.BOT_FACTORIES
        assert bot_catalog.get_bot_spec(spec.id) == spec
        assert spec.summary and spec.benchmark
        d = spec.to_dict()
        assert d["id"] == spec.id and d["version"] == spec.version

    for mode in ("base", "ck", "seafarers"):
        mode_specs = bot_catalog.list_bots(mode=mode)
        assert 2 <= len(mode_specs) <= 4
        assert any(s.version == "v1" for s in mode_specs)
        assert any(s.version == "v2" for s in mode_specs)
        assert bot_catalog.best_bot_id(mode) in bot_catalog.BOT_FACTORIES
        assert bot_catalog.best_bot_id(mode, trading=True) in bot_catalog.BOT_FACTORIES

    with pytest.raises(ValueError):
        bot_catalog.list_bots(mode="invalid")
    with pytest.raises(ValueError):
        bot_catalog.get_bot_spec("no_such_bot")
    with pytest.raises(ValueError):
        bot_catalog.make_bot("no_such_bot", 0)


@pytest.mark.parametrize("mode,scenario,expansions,bot_id", [
    ("base", "base", [], "base_v1_tuned"),
    ("base", "base", [], "base_v2_snake"),
    ("base", "base", [], "base_v2_snake_trader"),
    ("ck", "base", ["cities_knights"], "ck_v1_room"),
    ("ck", "base", ["cities_knights"], "ck_v2_snake"),
    ("ck", "base", ["cities_knights"], "ck_v2_snake_trader"),
    ("seafarers", "new-shores", ["seafarers"], "seafarers_v1_room"),
    ("seafarers", "new-shores", ["seafarers"], "seafarers_v2_snake"),
])
def test_catalog_bots_choose_legal_setup_action(mode, scenario, expansions, bot_id):
    game = SeafarersGame(scenario, 4, seed=42, cities_knights=("cities_knights" in expansions))
    actor = game.acting_players[0]
    obs = bot_observation(game, actor)
    policy = bot_catalog.make_bot(bot_id, seed=7)
    action = policy.choose_action(obs)
    assert action in obs["action_templates"]


@pytest.mark.parametrize("scenario,expansions,kind", [
    ("base", [], "builder-v2"),
    ("base", [], "builder-v2-trader"),
    ("base", ["cities_knights"], "builder-v2"),
    ("base", ["cities_knights"], "builder-v2-trader"),
    ("new-shores", [], "builder-v2"),
    ("new-shores", ["cities_knights"], "builder-v2"),
])
def test_room_supports_builder_v2_and_trader(scenario, expansions, kind):
    assert "builder-v2" in BOT_POLICIES and "builder-v2-trader" in BOT_POLICIES
    assert BOT_LABELS["builder-v2"] == "Builder v2"
    assert BOT_LABELS["builder-v2-trader"] == "Builder v2 + Trader"

    room = Room("TEST01", scenario, 4, "Host", expansions=expansions, seed=11, options={"domestic_trade": True})
    assert "builder-v2" in room.available_bot_policies
    if scenario == "base":
        assert "builder-v2-trader" in room.available_bot_policies
    else:
        assert "builder-v2-trader" not in room.available_bot_policies

    room.fill_bots(room.host_token, room.revision, policy=kind)
    assert all(s["bot_policy"] == kind for s in room.seats[1:])

    # Verify policy instantiation & one legal move directly
    policy = bot_catalog.playable_v2_bot(kind, scenario, expansions, seed=11)
    game = SeafarersGame(scenario, 4, seed=11, cities_knights=("cities_knights" in expansions))
    obs = bot_observation(game, game.acting_players[0])
    action = policy.choose_action(obs)
    assert action in obs["action_templates"]


def test_room_gates_builder_v2_trader_when_trade_disabled():
    room = Room("TEST02", "base", 4, "Host", expansions=["cities_knights"], seed=11,
                options={"domestic_trade": False})
    assert "builder-v2" in room.available_bot_policies
    assert "builder-v2-trader" not in room.available_bot_policies
    with pytest.raises(ValueError, match="player trades"):
        room.fill_bots(room.host_token, room.revision, policy="builder-v2-trader")
