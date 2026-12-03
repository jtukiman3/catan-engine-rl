"""Regression tests for bot and live-room correctness fixes (B1-B7)."""
from collections import Counter

import pytest

from catan_engine.builder import BuildPolicy
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.expansion_tactics import immediate_win
from catan_engine.model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Route, RouteKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import RoomApplication


def _clear_hand(game: SeafarersGame, pid: int) -> None:
    p = game.players[pid]
    for r in Resource:
        game.bank[r] += p.resources[r]
        p.resources[r] = 0
    for c in Commodity:
        game.commodity_bank[c] += p.commodities[c]
        p.commodities[c] = 0


def _give(game: SeafarersGame, pid: int, **cards: int) -> None:
    p = game.players[pid]
    for name, count in cards.items():
        if name in Resource.__members__:
            r = Resource[name]
            p.resources[r] += count
            game.bank[r] = max(0, game.bank[r] - count)
        else:
            c = Commodity[name]
            p.commodities[c] += count
            game.commodity_bank[c] = max(0, game.commodity_bank[c] - count)


def test_b1_local_bot_rejects_extortion_and_confirms_clean_accepts():
    for seed in range(25):
        game = SeafarersGame("base", 3, seed=seed + 1)
        game.trade_review = True
        game.players[1].is_bot = True
        game.players[2].is_bot = True
        _clear_hand(game, 0)
        _clear_hand(game, 1)
        _give(game, 0, WOOL=1)
        _give(game, 1, ORE=3, GRAIN=2)
        # Round 1: human demands 3 ORE for 1 WOOL -> bot must never accept.
        game.phase, game.current_player, game.acting_players = "action", 0, [0]
        game.act(0, {"type": "propose_trade", "to": 1, "give": {"WOOL": 1}, "receive": {"ORE": 3}})
        assert game.bot_step(1)["type"] == "reject_trade"

        # Round 2 extortion: bot proposes 1 ORE for 1 WOOL; human counters demanding 3 ORE + 2 GRAIN for 1 WOOL.
        game.phase, game.current_player, game.acting_players = "action", 1, [1]
        game.act(1, {"type": "propose_trade", "to": 0, "give": {"ORE": 1}, "receive": {"WOOL": 1}})
        game.act(0, {"type": "counter_trade", "id": game.pending_trade["id"],
                     "give": {"WOOL": 1}, "receive": {"ORE": 3, "GRAIN": 2}})
        assert game.acting_players == [1]
        assert game.bot_step(1)["type"] == "cancel_trade"

        # Round 2 clean accept: bot proposes 1 ORE for 1 WOOL; human accepts -> bot confirms 100%.
        game.act(1, {"type": "propose_trade", "to": 0, "give": {"ORE": 1}, "receive": {"WOOL": 1}})
        game.act(0, {"type": "accept_trade", "id": game.pending_trade["id"]})
        assert game.acting_players == [1]
        assert game.bot_step(1) == {"type": "confirm_trade", "id": 3, "player": 0}


def test_b1_builder_and_expansion_builder_handle_confirm_trade_safely():
    game = SeafarersGame("base", 3, seed=7)
    game.trade_review = True
    _clear_hand(game, 0)
    _clear_hand(game, 1)
    _give(game, 0, ORE=2, GRAIN=2)
    _give(game, 1, WOOL=2)
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    game.act(0, {"type": "propose_trade", "to": 1, "give": {"ORE": 1}, "receive": {"WOOL": 1}})
    tid = game.pending_trade["id"]
    game.act(1, {"type": "counter_trade", "id": tid, "give": {"WOOL": 1}, "receive": {"ORE": 2, "GRAIN": 2}})
    obs = bot_observation(game, 0)
    assert BuildPolicy(1).choose_action(obs) == {"type": "cancel_trade", "id": tid}
    assert ExpansionBuilder(1).choose_action(obs) == {"type": "cancel_trade", "id": tid}

    # Clean accept -> both confirm instead of crashing or cancelling.
    game.act(0, {"type": "cancel_trade", "id": tid})
    game.act(0, {"type": "propose_trade", "to": 1, "give": {"ORE": 1}, "receive": {"WOOL": 1}})
    tid2 = game.pending_trade["id"]
    game.act(1, {"type": "accept_trade", "id": tid2})
    obs2 = bot_observation(game, 0)
    assert BuildPolicy(1).choose_action(obs2) == {"type": "confirm_trade", "id": tid2, "player": 1}
    assert ExpansionBuilder(1).choose_action(obs2) == {"type": "confirm_trade", "id": tid2, "player": 1}


def test_b2_saboteur_and_wedding_keep_scarce_cards():
    game = SeafarersGame("base", 3, seed=4, cities_knights=True)
    v0 = sorted(game.board.vertices)[0]
    game.board.buildings[v0] = Building(0, BuildingKind.CITY)
    _clear_hand(game, 0)
    _give(game, 0, WOOL=5, ORE=1, PAPER=1)
    # Saboteur: discard 3 of 7 cards -> must drop 3 WOOL, keeping scarce ORE and PAPER.
    game.phase, game.acting_players = "progress_choice", [0]
    game.pending_progress_choice = {"kind": "saboteur", "actor": 1, "queue": [0], "counts": {0: 3}}
    obs = bot_observation(game, 0)
    for policy in (ExpansionBuilder(1), ExpansionBuilder(1, choice_policy="need")):
        picked = policy.choose_action(obs)["cards"]
        assert picked == {"WOOL": 3}

    # Wedding: give 2 cards to wedding actor -> must give 2 WOOL, never ORE or PAPER.
    game.pending_progress_choice = {"kind": "wedding", "actor": 1, "queue": [0]}
    obs_wedding = bot_observation(game, 0)
    for policy in (ExpansionBuilder(1), ExpansionBuilder(1, choice_policy="need")):
        picked = policy.choose_action(obs_wedding)["cards"]
        assert picked == {"WOOL": 2}


def test_b3_legacy_discard_balances_across_equal_surplus_piles():
    game = SeafarersGame("base", 3, seed=9)
    _clear_hand(game, 0)
    _give(game, 0, WOOL=4, BRICK=4, ORE=1)  # 9 cards -> discard 4
    game.phase, game.acting_players, game.pending_discards = "discard", [0], [0]
    obs = bot_observation(game, 0)
    dropped = ExpansionBuilder(1, choice_policy="legacy").choose_action(obs)["resources"]
    assert sum(dropped.values()) == 4
    assert dropped == {"WOOL": 2, "BRICK": 2}


def test_b4_target_value_unmasks_aqueduct_and_protects_commodities_on_discard():
    game = SeafarersGame("base", 3, seed=12, cities_knights=True)
    verts = sorted(game.board.vertices)
    # Place an own city + inactive knight (so activate_knight {GRAIN:1} is already funded!)
    # and connect an open settlement site needing 1 WOOL.
    v_city = verts[0]
    e0 = game.board.incident_edges(v_city)[0]
    v_next = e0.b if e0.a == v_city else e0.a
    e1 = next(e for e in game.board.incident_edges(v_next) if e.id != e0.id)
    v_site = e1.b if e1.a == v_next else e1.a
    game.board.buildings[v_city] = Building(0, BuildingKind.CITY)
    game.board.knights[v_next] = Knight(0, KnightLevel.BASIC, False)
    game.board.routes[e0.id] = Route(0, RouteKind.ROAD)
    game.board.routes[e1.id] = Route(0, RouteKind.ROAD)
    assert v_site not in game.board.buildings

    _clear_hand(game, 0)
    _give(game, 0, BRICK=1, LUMBER=1, GRAIN=1)  # activate_knight already funded; settlement missing 1 WOOL!
    game.phase, game.acting_players, game.pending_aqueduct = "choose_aqueduct", [0], {0}
    obs = bot_observation(game, 0)
    for seed in range(10):
        pick = ExpansionBuilder(seed, choice_policy="aqueduct").choose_action(obs)
        assert pick == {"type": "choose_aqueduct", "resource": "WOOL"}

    # Commodity protection on need_discard: holds City (3 ORE, 2 GRAIN) + Science L1 (1 PAPER) + 3 WOOL -> drop 4?
    # With 9 cards (3 ORE, 2 GRAIN, 1 PAPER, 3 WOOL), discard 4 -> must drop all 3 WOOL before touching City,
    # and for 8 cards (discard 4: 3 ORE, 2 GRAIN, 1 PAPER, 4 WOOL = 10 cards, discard 5 -> 4 WOOL + 1 non-city?
    # Let's test 8 cards -> discard 4: 3 ORE, 2 GRAIN, 1 PAPER, 4 WOOL = 10 cards -> discard 4 if count=4,
    # or 3 ORE, 2 GRAIN, 1 PAPER, 3 WOOL = 9 cards -> discard 4: 3 WOOL + 1 card; with 8 cards: 3 ORE, 2 GRAIN,
    # 1 PAPER, 2 WOOL -> discard 4? Better: 1 Settlement + 1 City, hand = {ORE: 3, GRAIN: 2, PAPER: 1, WOOL: 4} -> 10 cards, discard 5?
    # With 8 cards -> discard 4: hand = {ORE: 3, GRAIN: 2, PAPER: 2, WOOL: 1} vs {BRICK:1, LUMBER:1, WOOL:1, GRAIN:1, PAPER:1, ORE:3}!)
    game.board.buildings[v_site] = Building(0, BuildingKind.SETTLEMENT)
    _clear_hand(game, 0)
    _give(game, 0, ORE=3, GRAIN=2, PAPER=1, WOOL=3)  # 9 cards -> discard 4: 3 WOOL + keeps City or Paper?
    # Give 8 cards -> discard 4 where 4 WOOL are surplus: {ORE: 2, GRAIN: 1, PAPER: 1, WOOL: 4}!
    _clear_hand(game, 0)
    _give(game, 0, ORE=2, GRAIN=1, PAPER=1, WOOL=4)  # 8 cards -> discard 4: must drop all 4 WOOL, keeping PAPER!
    game.phase, game.acting_players, game.pending_discards = "discard", [0], [0]
    obs_disc = bot_observation(game, 0)
    discarded = ExpansionBuilder(1, choice_policy="need").choose_action(obs_disc)["resources"]
    assert discarded == {"WOOL": 4}


def test_b5_seafarers_development_cards_and_knight_immediate_win():
    game = SeafarersGame("new-shores", 3, seed=15)
    v0 = sorted(game.board.vertices)[0]
    game.board.buildings[v0] = Building(0, BuildingKind.SETTLEMENT)
    _clear_hand(game, 0)
    _clear_hand(game, 1)
    _clear_hand(game, 2)
    _give(game, 0, ORE=3)
    _give(game, 1, GRAIN=4)
    game.players[0].development = ["YEAR_OF_PLENTY"]
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    obs_yop = bot_observation(game, 0)
    yop = ExpansionBuilder(1).choose_action(obs_yop)
    assert yop == {"type": "play_development", "card": "YEAR_OF_PLENTY", "resources": ["GRAIN", "GRAIN"]}

    # Monopoly targets the resource rivals actually hold (GRAIN), not random.
    game.players[0].development = ["MONOPOLY"]
    obs_mono = bot_observation(game, 0)
    mono = ExpansionBuilder(1).choose_action(obs_mono)
    assert mono == {"type": "play_development", "card": "MONOPOLY", "resource": "GRAIN"}

    # Immediate Largest Army win via KNIGHT in roll or action phase.
    game.target_score = 5  # 1 settlement (1 VP) + 2 VP cards + 2 Largest Army = 5 VP!
    game.players[0].development = ["KNIGHT", "VICTORY_POINT", "VICTORY_POINT"]
    game.players[0].played_knights = 2
    for phase in ("roll", "action"):
        game.phase, game.current_player, game.acting_players = phase, 0, [0]
        obs_win = bot_observation(game, 0)
        assert immediate_win(obs_win) == {"type": "play_development", "card": "KNIGHT"}
        assert ExpansionBuilder(1).choose_action(obs_win) == {"type": "play_development", "card": "KNIGHT"}


def test_b6_greater_catan_moves_high_pip_token_to_prospective_new_land():
    from dataclasses import replace
    game = SeafarersGame("greater-catan", 3, seed=21)
    # Find two home land hexes and an outer hex with an open connected corner.
    from catan_engine.seafarers_maps import greater_catan_hexes
    home_ids, new_ids = greater_catan_hexes(game.scenario)
    dest_id = sorted(new_ids)[0]
    dest_hex = game.board.hexes[dest_id]
    dest_vert = dest_hex.vertices[0]
    inc_edge = game.board.incident_edges(dest_vert)[0]
    game.board.routes[inc_edge.id] = Route(0, RouteKind.SHIP)

    # Set two legal source home hexes owned by seat 0: one with number 6 (5 pips) and one with number 2 (1 pip).
    home_list = [hid for hid in sorted(home_ids) if game.board.hexes[hid].number is not None][:2]
    h_good, h_bad = home_list[0], home_list[1]
    game.board.hexes[h_good] = replace(game.board.hexes[h_good], number=6)
    game.board.hexes[h_bad] = replace(game.board.hexes[h_bad], number=2)
    game.board.buildings[game.board.hexes[h_good].vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[game.board.hexes[h_bad].vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    obs = {
        "actor": 0,
        "view": game.view(0),
        "action_templates": [
            {"type": "move_number_token", "hex": h_good, "number": 6, "destination_hex": dest_id},
            {"type": "move_number_token", "hex": h_bad, "number": 2, "destination_hex": dest_id},
        ],
    }
    chosen = ExpansionBuilder(1).choose_action(obs)
    assert chosen["number"] == 6 and chosen["hex"] == h_good


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_b7_live_room_records_rich_public_visible_events(backend):
    if backend == "rust":
        pytest.importorskip("catan_engine._catan_native")
    room, host = RoomApplication(jev_available=False, backend=backend).create({
        "scenario_id": "base", "player_count": 3, "seed": 77,
        "options": {"domestic_trade": False},
    })
    room.fill_bots(host, room.revision, policy="builder")
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    human = BuildPolicy(10)
    for _ in range(40):
        if 0 in room._acting_players():
            obs = bot_observation(room.game, 0)
            obs["view"]["visible_events"] = room._builder_events
            room.act(host, human.choose_action(obs), room.revision)
        if room.game.turn >= 4:
            break
    room._cancel_bot_timer()
    types = {e["action"]["type"] for e in room._builder_events}
    assert {"setup_settlement", "setup_route", "roll", "end_turn"} <= types
    assert all("material_changes" in e and "card_changes" in e for e in room._builder_events)
