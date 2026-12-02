"""Two-round player trades (web rooms): accept / decline / counter, then the proposer confirms one."""
from copy import deepcopy

import pytest

from catan_engine.game_stats import _executed_trade
from catan_engine.model import Resource
from catan_engine.seafarers import IllegalAction, SeafarersGame
from catan_engine.seafarers_logging import action_description
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot
from test_seafarers import _finish_setup


def review_game(players=4):
    game = SeafarersGame("base", players, seed=42)
    _finish_setup(game)
    game.phase, game.acting_players = "action", [0]
    game.trade_review = True
    for player in game.players:
        player.resources = {r: 0 for r in Resource}
        player.is_bot = False  # a room of humans unless a test says otherwise
    game.players[0].resources.update({Resource.GRAIN: 4, Resource.ORE: 1})
    game.players[1].resources.update({Resource.BRICK: 1, Resource.WOOL: 1})
    game.players[2].resources.update({Resource.BRICK: 2})
    for r in Resource:  # keep card conservation, so snapshots accept the position
        game.bank[r] = game.resource_supply - sum(p.resources[r] for p in game.players)
    return game


def test_acceptance_waits_for_the_proposer_who_picks_one_partner():
    game = review_game()
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 2}, "receive": {"BRICK": 1}})
    tid = game.pending_trade["id"]
    hands = deepcopy([p.resources for p in game.players])
    game.act(1, {"type": "accept_trade", "id": tid})
    assert [p.resources for p in game.players] == hands  # nothing moves on acceptance
    assert game.view(0)["legal_actions"] == [{"type": "confirm_trade", "id": tid, "player": 1},
                                             {"type": "cancel_trade", "id": tid}]
    game.act(2, {"type": "accept_trade", "id": tid})
    game.act(3, {"type": "reject_trade", "id": tid})
    assert game.phase == "trade_response" and game.acting_players == [0]
    statuses = [(r["player"], r["status"]) for r in game.view(3)["pending_trade"]["responses"]]
    assert statuses == [(1, "accepted"), (2, "accepted"), (3, "declined")]
    game.act(0, {"type": "confirm_trade", "id": tid, "player": 2})
    assert game.pending_trade is None and game.phase == "action" and game.acting_players == [0]
    assert game.players[0].resources[Resource.GRAIN] == 2 and game.players[0].resources[Resource.BRICK] == 1
    assert game.players[2].resources[Resource.GRAIN] == 2 and game.players[2].resources[Resource.BRICK] == 1
    assert game.players[1].resources == hands[1]


def test_open_request_takes_counter_offers_and_the_proposer_can_take_one_early():
    game = review_game()
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 4}, "receive": {}})
    tid = game.pending_trade["id"]
    legal = {a["type"] for a in game.view(1)["legal_actions"]}
    assert legal == {"counter_trade", "reject_trade"}  # nothing concrete to accept
    with pytest.raises(IllegalAction):
        game.act(1, {"type": "accept_trade", "id": tid})
    with pytest.raises(IllegalAction):  # cannot offer cards you lack
        game.act(1, {"type": "counter_trade", "id": tid, "give": {"BRICK": 2}, "receive": {"GRAIN": 4}})
    game.act(1, {"type": "counter_trade", "id": tid, "give": {"BRICK": 1, "WOOL": 1}, "receive": {"GRAIN": 4}})
    assert game.acting_players == [2, 3]
    # The proposer may close the deal while others are still thinking.
    game.act(0, {"type": "confirm_trade", "id": tid, "player": 1})
    assert game.players[0].resources[Resource.GRAIN] == 0
    assert game.players[0].resources[Resource.BRICK] == 1 and game.players[0].resources[Resource.WOOL] == 1
    assert game.players[1].resources[Resource.GRAIN] == 4 and game.pending_trade is None


def test_everyone_declining_ends_the_offer_and_accept_none_cancels():
    game = review_game(3)
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 1}, "receive": {"BRICK": 1}})
    tid = game.pending_trade["id"]
    for pid in (1, 2):
        game.act(pid, {"type": "reject_trade", "id": tid})
    assert game.pending_trade is None and game.phase == "action"
    game.act(0, {"type": "propose_trade", "to": 2, "give": {"GRAIN": 1}, "receive": {"BRICK": 1}})
    tid = game.pending_trade["id"]
    game.act(2, {"type": "accept_trade", "id": tid})
    assert game.acting_players == [0]
    hands = deepcopy([p.resources for p in game.players])
    game.act(0, {"type": "cancel_trade", "id": tid})
    assert game.pending_trade is None and [p.resources for p in game.players] == hands


def test_confirm_rejects_decliners_and_stale_cards():
    game = review_game()
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 2}, "receive": {"BRICK": 1}})
    tid = game.pending_trade["id"]
    game.act(1, {"type": "reject_trade", "id": tid})
    game.act(2, {"type": "accept_trade", "id": tid})
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "confirm_trade", "id": tid, "player": 1})
    game.players[2].resources[Resource.BRICK] = 0  # e.g. a Saboteur took it in the meantime
    assert all(a["type"] != "confirm_trade" for a in game.view(0)["legal_actions"])
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "confirm_trade", "id": tid, "player": 2})
    with pytest.raises(IllegalAction):  # only the proposer confirms
        game.act(3, {"type": "confirm_trade", "id": tid, "player": 2})


def test_classic_games_keep_one_round_trades():
    game = review_game()
    del game.trade_review
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 2}, "receive": {"BRICK": 1}})
    assert "responses" not in game.pending_trade
    assert all(a["type"] != "counter_trade" for a in game.view(1)["legal_actions"])
    game.act(0, {"type": "cancel_trade", "id": game.pending_trade["id"]})
    with pytest.raises(IllegalAction):  # open requests need the two-round flow
        game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 1}, "receive": {}})


def test_bots_are_never_offered_counter_offers():
    game = review_game()
    game.players[1].is_bot = True
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 2}, "receive": {"BRICK": 1}})
    assert {a["type"] for a in game.view(1)["legal_actions"]} == {"accept_trade", "reject_trade"}
    assert "counter_trade" in {a["type"] for a in game.view(2)["legal_actions"]}


def test_review_state_survives_snapshots():
    game = review_game()
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 2}, "receive": {"BRICK": 1}})
    tid = game.pending_trade["id"]
    game.act(1, {"type": "counter_trade", "id": tid, "give": {"WOOL": 1}, "receive": {"GRAIN": 1}})
    game.act(2, {"type": "accept_trade", "id": tid})
    loaded = import_snapshot(export_snapshot(game))
    assert loaded.pending_trade == game.pending_trade and loaded.acting_players == [3]
    game.act(3, {"type": "reject_trade", "id": tid})
    loaded = import_snapshot(export_snapshot(game))
    assert loaded.acting_players == [0]
    loaded.act(0, {"type": "confirm_trade", "id": tid, "player": 1})
    assert loaded.players[1].resources[Resource.GRAIN] == 1


def test_stats_and_log_follow_the_confirmed_terms():
    game = review_game()
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"GRAIN": 4}, "receive": {}})
    tid = game.pending_trade["id"]
    game.act(1, {"type": "counter_trade", "id": tid, "give": {"BRICK": 1}, "receive": {"GRAIN": 2}})
    accept = {"type": "accept_trade", "id": tid}
    assert _executed_trade(game.pending_trade, 1, accept) is None
    confirm = {"type": "confirm_trade", "id": tid, "player": 1}
    done = _executed_trade(game.pending_trade, 0, confirm)
    assert done["responder"] == 1 and done["give"][Resource.GRAIN] == 2 and done["receive"][Resource.BRICK] == 1
    before = game.view(0)
    game.act(0, confirm)
    text = action_description(before, confirm, game.view(0))
    assert text["summary"] == "Completed a trade." and "2 grain" in text["details"][0].lower()


@pytest.mark.parametrize("card", ["SPY", "MASTER_MERCHANT"])
def test_room_view_names_whose_hand_spy_and_master_merchant_reveal(card):
    from catan_engine.seafarers_server import RoomApplication

    app = RoomApplication()
    room, host = app.create({"name": "Host", "scenario_id": "base", "player_count": 3,
                             "expansions": ["cities_knights"]})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    room.bot_control(host, {"command": "pause", "revision": room.revision})
    game = room.game
    _finish_setup(game)
    game.phase, game.acting_players, game.current_player = "action", [0], 0
    game.barbarians_have_attacked = True
    game.players[0].progress_cards = [card]
    game.players[1].progress_cards = ["INVENTOR", "INVENTOR", "BISHOP"]
    game.players[1].resources[Resource.ORE] += 2
    game.players[1].progress_vp = 3  # Master Merchant targets a player with more VP
    play = next((a for a in game.view(0)["legal_actions"]
                 if a["type"] == "play_progress" and a.get("card") == card and a.get("player") == 1), None)
    assert play is not None, [a for a in game.view(0)["legal_actions"] if a["type"] == "play_progress"]
    room.act(host, play, room.revision)
    choice = room.view(host)["game"]["progress_choice"]
    assert choice["kind"] == card.lower() and choice["target"] == 1
    if card == "SPY":
        assert sorted(choice["revealed_progress_cards"]) == ["BISHOP", "INVENTOR", "INVENTOR"]
    else:
        assert choice["cards"]["ORE"] >= 2 and "revealed_progress_cards" not in choice
    app.close()
