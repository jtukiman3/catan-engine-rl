"""Unit tests for UniversalTradeNegotiator, CarbonTradeWrapper, and the Synthetic Human-Archetype Arena."""
from catan_engine.carbon_policies import base_carbon, ck_carbon
from catan_engine.model import Building, BuildingKind, Commodity, Resource
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.trade_arena import CarbonTradeWrapper, CounterHagglerHuman, ExtortionistHuman, UniversalTradeNegotiator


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


def test_carbon_trader_zero_exploitability_against_extortionist_shark():
    game = SeafarersGame("base", 3, seed=31)
    game.trade_review = True
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[verts[6]] = Building(1, BuildingKind.SETTLEMENT)
    game.board.buildings[verts[12]] = Building(2, BuildingKind.SETTLEMENT)
    _give(game, 0, WOOL=3)
    _give(game, 1, ORE=3, GRAIN=2, WOOL=2)

    shark = ExtortionistHuman(base_carbon(1), seed=1)
    bot = CarbonTradeWrapper(base_carbon(2))

    # Shark proposes 1 WOOL for 3 ORE -> CarbonTradeWrapper must reject 100%!
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    offer = shark.choose_action(bot_observation(game, 0))
    assert offer["type"] == "propose_trade"
    game.act(0, offer)
    resp = bot.choose_action(bot_observation(game, 1))
    assert resp["type"] == "reject_trade"


def test_carbon_trader_confirms_beneficial_counter_and_supports_ck_commodities():
    game = SeafarersGame("base", 3, seed=44, cities_knights=True)
    game.trade_review = True
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(0, BuildingKind.CITY)
    game.board.buildings[verts[8]] = Building(1, BuildingKind.CITY)
    # Seat 0 has {ORE: 2, GRAIN: 2, CLOTH: 3, PAPER: 0} -> needs 1 PAPER for L1 Science (or 1 ORE for City)!
    for p in range(3):
        for r in Resource:
            game.bank[r] += game.players[p].resources[r]
            game.players[p].resources[r] = 0
        for c in Commodity:
            game.commodity_bank[c] += game.players[p].commodities[c]
            game.players[p].commodities[c] = 0
    _give(game, 0, CLOTH=3, WOOL=2)
    _give(game, 1, PAPER=2)

    bot0 = CarbonTradeWrapper(ck_carbon(1))
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    prop = bot0.choose_action(bot_observation(game, 0))
    assert prop["type"] == "propose_trade"
    game.act(0, prop)
    tid = game.pending_trade["id"]

    # Human seat 1 counters: offers 1 PAPER (completing seat 0's Science L1!) for 2 CLOTH (surplus!)
    game.act(1, {"type": "counter_trade", "id": tid, "give": {"PAPER": 1}, "receive": {"CLOTH": 2}})
    game.act(2, {"type": "reject_trade", "id": tid})
    assert game.acting_players == [0]
    # Legacy TradeWrapper crashed on C&K and ignored all counters; CarbonTradeWrapper confirms!
    confirm = bot0.choose_action(bot_observation(game, 0))
    assert confirm == {"type": "confirm_trade", "id": tid, "player": 1}


def test_carbon_trader_answers_human_open_request_when_counter_allowed():
    game = SeafarersGame("base", 3, seed=52)
    game.trade_review = True
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(1, BuildingKind.SETTLEMENT)
    for p in range(3):
        for r in Resource:
            game.bank[r] += game.players[p].resources[r]
            game.players[p].resources[r] = 0
    _give(game, 0, ORE=2)
    _give(game, 1, ORE=2, GRAIN=2, WOOL=3)  # Seat 1 needs 1 ORE to complete City, has 3 surplus WOOL!
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    # Human seat 0 sends an open request: offering 1 ORE for "name your price" (receive={})
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"ORE": 1}, "receive": {}})
    # When counter_trade is enabled in observation templates, CarbonTradeWrapper replies with a fair counter!
    obs = game.view(1)
    obs_wrapped = {"actor": 1, "view": obs, "action_templates": [
        {"type": "counter_trade", "id": game.pending_trade["id"]},
        {"type": "reject_trade", "id": game.pending_trade["id"]},
    ]}
    bot1 = CarbonTradeWrapper(base_carbon(2))
    reply = bot1.choose_action(obs_wrapped)
    assert reply["type"] == "counter_trade"
    assert reply["receive"] == {"ORE": 1} and "WOOL" in reply["give"]


def test_carbon_and_carbon_trader_play_in_rooms_including_6p_and_autosave(tmp_path):
    from catan_engine.seafarers_server import RoomApplication

    # 1. 6-player paired-turn C&K room with 'carbon' bots + autosave recovery!
    app = RoomApplication(jev_available=False, save_dir=tmp_path)
    room, host = app.create({
        "scenario_id": "base", "player_count": 6, "seed": 101,
        "expansions": ["cities_knights"], "options": {"domestic_trade": False},
    })
    assert "carbon" in room.view(host)["bot_policies"]
    assert "carbon-trader" not in room.view(host)["bot_policies"]  # domestic_trade=False
    room.fill_bots(host, room.revision, policy="carbon")
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    human = ck_carbon(101)
    for _ in range(30):
        if 0 in room._acting_players():
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
        if room.game.turn >= 2:
            break
    assert not room.bot_error
    code = room.code
    app.close()

    # Recover saved room from disk
    app2 = RoomApplication(jev_available=False, save_dir=tmp_path)
    restored = app2.rooms[code]
    assert restored.seats[1]["bot_policy"] == "carbon"
    app2.close()

    # 2. 3-player room with 'carbon-trader' bots
    app3 = RoomApplication(jev_available=False)
    t_room, t_host = app3.create({"scenario_id": "base", "player_count": 3, "seed": 202})
    assert "carbon-trader" in t_room.view(t_host)["bot_policies"]
    t_room.fill_bots(t_host, t_room.revision, policy="carbon-trader")
    t_room.configure(t_host, {"revision": t_room.revision, "ready": True})
    t_room.start(t_host, t_room.revision)
    assert not t_room.bot_error
    t_room._cancel_bot_timer()
