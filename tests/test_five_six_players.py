"""Official paired-turn extension behavior at the playable-table boundary.

Sources: CATAN 5–6 (2025), pp.1–3; paired-players rules (2021), pp.2,4;
Cities & Knights 5–6 (2025), pp.2–4. URLs are in SEAFARERS_STATUS.md.
"""
from collections import Counter
from copy import deepcopy
import json

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.benchmark import check_invariants
from catan_engine.model import BuildingKind, Commodity, EventDie, Resource, Route, RouteKind, Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_maps import SCENARIO_METADATA, build_scenario
from catan_engine.seafarers_server import RoomApplication
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot
from catan_engine.seafarers_testing import edit_position, prepare_play


def setup(count=6, *, ck=False, random_start=False, turn_rule="paired"):
    game = SeafarersGame("base", count, seed=17, cities_knights=ck, random_start=random_start, turn_rule=turn_rule)
    while game.phase.startswith("setup_"):
        pid = game.current_player
        game.act(pid, game._legal_actions(pid)[0])
    return game


def produce(game):
    assert game.phase == "roll"
    game._resolve_roll(game.current_player, (2, 3), EventDie.TRADE if game.cities_knights else None)
    assert game.phase == "action"


def end(game):
    game.act(game.current_player, {"type": "end_turn"})


def grant(game, pid, **resources):
    for name, amount in resources.items():
        resource = Resource[name]
        game.players[pid].resources[resource] += amount
        game.bank[resource] -= amount


@pytest.mark.parametrize("count", [5, 6])
def test_expanded_board_and_supplies(count):
    game = SeafarersGame("base", count, seed=1)
    frame = set(game.layout["frame_hex_ids"])
    assert Counter(h.terrain for h in game.board.hexes.values() if h.id not in frame) == {
        Terrain.FOREST: 6, Terrain.PASTURE: 6, Terrain.FIELDS: 6,
        Terrain.HILLS: 5, Terrain.MOUNTAINS: 5, Terrain.DESERT: 2,
    }
    assert Counter(h.number for h in game.board.hexes.values() if h.id not in frame) == {
        None: 2, 2: 2, 12: 2, **{n: 3 for n in (3, 4, 5, 6, 8, 9, 10, 11)},
    }
    assert len(game.scenario.ports) == 11
    assert Counter(p.resource for p in game.scenario.ports) == {None: 5, Resource.WOOL: 2,
        **{r: 1 for r in Resource if r is not Resource.WOOL}}
    assert len({v for p in game.scenario.ports for v in p.vertices}) == 22
    assert set(game.bank.values()) == {24}
    assert Counter(game.development_deck) == {"KNIGHT": 20, "VICTORY_POINT": 5,
        "ROAD_BUILDING": 3, "YEAR_OF_PLENTY": 3, "MONOPOLY": 3}
    assert game.board.pirate_hex is None and not game.scenario.allow_ships
    ck = SeafarersGame("base", count, cities_knights=True)
    assert set(ck.commodity_bank.values()) == {18}
    assert ck.development_deck == [] and ck.target_score == 13


@pytest.mark.parametrize("count", [5, 6])
@pytest.mark.parametrize("ck", [False, True])
@pytest.mark.parametrize("random_start", [False, True])
def test_setup_and_complete_paired_rotation(count, ck, random_start):
    game = setup(count, ck=ck, random_start=random_start)
    first = game.current_player
    assert game.setup_order == [(first+i) % count for i in range(count)] + [(first+i) % count for i in reversed(range(count))]
    for p in game.players:
        buildings = [b for b in game.board.buildings.values() if b.owner == p.id]
        assert len(buildings) == 2
        assert sum(b.kind is BuildingKind.CITY for b in buildings) == int(ck)
    for offset in range(count + 1):
        normal, special = (first + offset) % count, (first + offset + 3) % count
        assert (game.current_player, game.phase, game.special_turn) == (normal, "roll", False)
        produce(game)
        roll_count = sum(game.roll_counts.values())
        end(game)
        assert (game.current_player, game.phase, game.special_turn) == (special, "action", True)
        assert game.normal_turn_player == normal
        assert game.view(special)["paired_turn"] == {"normal_player": normal, "special_player": special, "is_special": True}
        assert not any(a["type"] in {"roll", "propose_trade"} for a in game._legal_actions(special))
        end(game)
        assert sum(game.roll_counts.values()) == roll_count
    assert game.turn == 2 * (count + 1)


def test_special_turn_rejects_roll_player_trade_and_wrong_seat_but_allows_bank():
    game = setup()
    produce(game)
    end(game)
    grant(game, 3, BRICK=4)
    before = export_snapshot(game)
    for pid, action in [(3, {"type": "roll"}), (0, {"type": "end_turn"}),
                        (3, {"type": "propose_trade", "to": 1, "give": {"BRICK": 1}, "receive": {"ORE": 1}})]:
        with pytest.raises(IllegalAction):
            game.act(pid, action)
        assert export_snapshot(game) == before
    assert any(a["type"] == "maritime_trade" for a in game._legal_actions(3))
    ore = game.players[3].resources[Resource.ORE]
    game.act(3, {"type": "maritime_trade", "give": "BRICK", "get": "ORE"})
    assert game.players[3].resources[Resource.ORE] == ore + 1


@pytest.mark.parametrize("purchase_special", [False, True])
def test_development_cards_wait_for_next_personal_action_turn(purchase_special):
    game = setup()
    produce(game)
    if purchase_special:
        end(game)
    pid = game.current_player
    grant(game, pid, WOOL=1, GRAIN=1, ORE=1)
    game.development_deck.remove("MONOPOLY")
    game.development_deck.append("MONOPOLY")
    game.act(pid, {"type": "buy_development"})
    assert not any(a["type"] == "play_development" for a in game._legal_actions(pid))
    end(game)
    while game.current_player != pid:
        if game.phase == "roll":
            produce(game)
        end(game)
    assert game.special_turn != purchase_special
    game.act(pid, {"type": "play_development", "card": "MONOPOLY", "resource": "ORE"})
    assert game.played_development_this_turn
    assert not any(a["type"] == "play_development" for a in game._legal_actions(pid))


@pytest.mark.parametrize("special", [False, True])
def test_either_paired_player_can_win_and_game_stops_immediately(special):
    game = setup()
    produce(game)
    if special:
        end(game)
    pid = game.current_player
    game.target_score = 3
    grant(game, pid, GRAIN=2, ORE=3)
    action = next(a for a in game._legal_actions(pid) if a["type"] == "build_city")
    game.act(pid, action)
    assert game.winner == pid and game.phase == "game_over" and not game.acting_players
    with pytest.raises(IllegalAction, match="over"):
        end(game)


def test_ck_knight_and_progress_timing_on_special_turn():
    game = SeafarersGame("base", 6, cities_knights=True, seed=17)
    vertices = next(iter(game.board.hexes.values())).vertices[:4]
    for a, b in zip(vertices, vertices[1:]):
        edge = next(e for e in game.board.incident_edges(a) if e.other(a) == b)
        game.board.routes[edge.id] = Route(3, RouteKind.ROAD, -1)
    game = prepare_play(game, {"player": 0, "phase": "roll"})
    produce(game)
    end(game)
    pid = game.current_player
    grant(game, pid, WOOL=3, ORE=3, GRAIN=2)
    recruit = next(a for a in game._legal_actions(pid) if a["type"] == "build_knight")
    game.act(pid, recruit)
    vertex = recruit["vertex"]
    game.act(pid, {"type": "activate_knight", "vertex": vertex})
    game.act(pid, {"type": "promote_knight", "vertex": vertex})
    assert not any(a["type"] in {"move_knight", "promote_knight", "chase_token"} for a in game._legal_actions(pid))
    for card in ["MERCHANT_FLEET", "ALCHEMIST"]:
        track = next(t for t, cards in game.progress_decks.items() if card in cards)
        game.progress_decks[track].remove(card)
        game.players[pid].progress_cards.append(card)
    game.act(pid, {"type": "play_progress", "card": "MERCHANT_FLEET", "material": "ORE"})
    assert game.players[pid].merchant_fleet is Resource.ORE
    with pytest.raises(IllegalAction):
        game.act(pid, {"type": "play_progress", "card": "ALCHEMIST", "dice": [1, 1]})
    end(game)
    assert game.players[pid].merchant_fleet is None
    while game.current_player != pid:
        if game.phase == "roll":
            produce(game)
        end(game)
    assert game.phase == "roll"
    produce(game)
    assert any(a["type"] == "move_knight" for a in game._legal_actions(pid))


def test_ck_discard_progress_finishes_special_turn_before_next_roll():
    game = setup(ck=True)
    produce(game)
    end(game)
    game.players[3].progress_cards = game.progress_decks["SCIENCE"][:5]
    del game.progress_decks["SCIENCE"][:5]
    end(game)
    assert game.phase == "discard_progress" and game.special_turn
    game.act(3, {"type": "discard_progress", "card": game.players[3].progress_cards[0]})
    assert (game.current_player, game.normal_turn_player, game.special_turn, game.phase) == (1, 1, False, "roll")


@pytest.mark.parametrize("count", [5, 6])
def test_snapshots_preserve_special_turn_choices_and_resume(count):
    game = setup(count)
    produce(game)
    end(game)
    game.development_deck.remove("KNIGHT")
    game.players[3].development.append("KNIGHT")
    game.act(3, {"type": "play_development", "card": "KNIGHT"})
    assert game.phase == "move_token"
    loaded = import_snapshot(json.loads(json.dumps(export_snapshot(game))))
    assert export_snapshot(loaded) == export_snapshot(game)
    while game.phase != "action":
        action = game._legal_actions(game.current_player)[0]
        game.act(game.current_player, action)
        loaded.act(loaded.current_player, action)
    end(game)
    end(loaded)
    assert export_snapshot(loaded) == export_snapshot(game)
    assert game.current_player == 1 and game.phase == "roll"


def test_snapshot_rejects_inconsistent_special_turn_and_migrates_old_files():
    game = setup()
    produce(game)
    end(game)
    for change in [{"normal_turn_player": 1}, {"phase": "roll"}]:
        invalid = deepcopy(game)
        invalid.__dict__.update(change)
        with pytest.raises(ValueError, match="paired"):
            import_snapshot(export_snapshot(invalid))
    old = export_snapshot(setup(3))
    old["state"]["items"] = [pair for pair in old["state"]["items"] if pair[0] not in {"normal_turn_player", "special_turn"}]
    restored = import_snapshot(old)
    assert not restored.special_turn and len(restored.players) == 3


def test_extended_editor_supply_and_fresh_boundary():
    game = setup(ck=True)
    produce(game)
    end(game)
    # Return hands first so the entire extended supply is available to one seat.
    for p in game.players:
        game = edit_position(game, {"kind": "hand", "player": p.id,
            "resources": {r.name: 0 for r in Resource}, "commodities": {c.name: 0 for c in Commodity}})
    game = edit_position(game, {"kind": "hand", "player": 5,
        "resources": {r.name: 24 for r in Resource}, "commodities": {c.name: 18 for c in Commodity}})
    game = prepare_play(game, {"player": 5, "phase": "action"})
    assert not game.special_turn and game.normal_turn_player == 5
    end(game)
    assert game.special_turn and game.current_player == 2


@pytest.mark.parametrize("count", [5, 6])
def test_rooms_authenticate_every_seat_and_support_humans_and_bots(count):
    app = RoomApplication()
    room, host = app.create({"scenario_id": "base", "player_count": count, "name": "Host"})
    tokens = [host] + [room.join(f"Guest {i}")[0] for i in range(1, count)]
    with pytest.raises(ValueError, match="full"):
        room.join("Seventh")
    for token in tokens:
        room.configure(token, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    for pid, token in enumerate(tokens):
        view = room.view(token)
        assert view["seat"] == view["game"]["you"]["id"] == pid
        assert len(view["seats"]) == count
    bots, host = app.create({"scenario_id": "base", "player_count": count, "name": "Host"})
    bots.fill_bots(host, bots.revision)
    bots.configure(host, {"revision": bots.revision, "ready": True})
    bots.start(host, bots.revision)
    assert sum(p.is_bot for p in bots.game.players) == count - 1


def test_seafarers_does_not_silently_reuse_four_player_boards():
    for item in SCENARIO_METADATA:
        if item["id"] not in ("oceania", "greater-catan", "treasure-islands"):
            assert item["player_counts"] == (3, 4, 5, 6)
            assert len(build_scenario(item["id"], 6).board.hexes) > len(build_scenario(item["id"], 4).board.hexes)
        else:
            # No authoritative 5-6 player rules: refuse rather than reuse a 4-player board.
            assert item["player_counts"] == (3, 4)
            with pytest.raises(ValueError, match="3 or 4"):
                build_scenario(item["id"], 6)


@pytest.mark.parametrize("count", [5, 6])
def test_extended_private_rl_replay(count):
    env = SeafarersEnv("base", count, max_steps=100)
    observation = env.reset(seed=17)
    policies = [RandomPolicy(i) for i in range(count)]
    while env.actor is not None:
        result = env.step(env.actor, policies[env.actor].choose_action(observation))
        observation = result["observation"]
        check_invariants(env)
    replayed = SeafarersEnv.replay(json.loads(json.dumps(env.replay_record())))
    assert replayed.fingerprint() == env.fingerprint()


@pytest.mark.parametrize("count", [5, 6])
@pytest.mark.parametrize("ck", [False, True])
def test_classic_beta_builds_clockwise_then_resumes_next_normal_turn(count, ck):
    game = setup(count, ck=ck, random_start=True, turn_rule="classic")
    first = game.current_player
    produce(game)
    end(game)
    for offset in range(1, count):
        pid = (first + offset) % count
        assert game.current_player == pid and game.classic_special_build
        assert game.normal_turn_player == first
        assert game.phase == "action" and game.winner is None
        if not ck:
            loaded = import_snapshot(export_snapshot(game))
            assert loaded.view(pid) == game.view(pid)
        end(game)
    assert game.current_player == (first + 1) % count
    assert game.phase == "roll" and not game.special_turn
    assert sum(game.roll_counts.values()) == 1


def test_classic_beta_disallows_trades_cards_rolls_and_defers_victory():
    game = setup(turn_rule="classic")
    produce(game)
    end(game)
    assert game.current_player == 1
    grant(game, 1, GRAIN=3, ORE=4, WOOL=1, BRICK=4)
    game.development_deck.remove("MONOPOLY")
    game.players[1].development.append("MONOPOLY")
    game.target_score = 3
    allowed = {a["type"] for a in game._legal_actions(1)}
    assert "buy_development" in allowed and "build_city" in allowed
    for action in [{"type": "roll"}, {"type": "maritime_trade", "give": "BRICK", "get": "ORE"},
                   {"type": "play_development", "card": "MONOPOLY", "resource": "ORE"},
                   {"type": "propose_trade", "to": 2, "give": {"BRICK": 1}, "receive": {"ORE": 1}}]:
        assert action["type"] not in allowed
        before = export_snapshot(game)
        with pytest.raises(IllegalAction, match="classic"):
            game.act(1, action)
        assert export_snapshot(game) == before
    game.act(1, next(a for a in game._legal_actions(1) if a["type"] == "build_city"))
    assert game._score(1, True) == 3 and game.winner is None
    while game.special_turn:
        end(game)
    assert game.winner == 1 and game.phase == "game_over"


def test_classic_card_purchase_is_ready_for_next_normal_turn():
    game = setup(turn_rule="classic")
    produce(game)
    end(game)
    grant(game, 1, WOOL=1, GRAIN=1, ORE=1)
    game.development_deck.remove("MONOPOLY")
    game.development_deck.append("MONOPOLY")
    game.act(1, {"type": "buy_development"})
    while game.special_turn:
        end(game)
    assert game.current_player == 1 and game.phase == "roll"
    game.act(1, {"type": "play_development", "card": "MONOPOLY", "resource": "ORE"})
    assert game.played_development_this_turn


def test_classic_ck_allows_construction_activation_promotion_but_no_card_or_knight_actions():
    game = setup(ck=True, turn_rule="classic")
    produce(game)
    end(game)
    grant(game, 1, WOOL=3, ORE=3, GRAIN=1)
    game.players[1].commodities[Commodity.PAPER] += 1
    game.commodity_bank[Commodity.PAPER] -= 1
    actions = game._legal_actions(1)
    game.act(1, next(a for a in actions if a["type"] == "build_knight"))
    game.act(1, next(a for a in game._legal_actions(1) if a["type"] == "activate_knight"))
    game.act(1, next(a for a in game._legal_actions(1) if a["type"] == "promote_knight"))
    game.act(1, next(a for a in game._legal_actions(1) if a["type"] == "improve_city"))
    assert game.players[1].improvements["SCIENCE"] == 1
    for kind in ["play_progress", "move_knight", "displace_knight", "chase_token", "move_ship"]:
        assert not any(a["type"] == kind for a in game._legal_actions(1))
        with pytest.raises(IllegalAction, match="classic"):
            game.act(1, {"type": kind})


def test_classic_option_roundtrips_through_room_and_snapshot():
    app = RoomApplication()
    room, host = app.create({"scenario_id": "base", "player_count": 6, "options": {"turn_rule": "classic"}})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    assert room.game.turn_rule == room.view(host)["options"]["turn_rule"] == "classic"
    assert import_snapshot(export_snapshot(room.game)).turn_rule == "classic"
    for count, rule in [(4, "classic"), (6, "unknown"), (6, True), (6, {})]:
        with pytest.raises(ValueError):
            app.create({"scenario_id": "base", "player_count": count, "options": {"turn_rule": rule}})
