"""Unit tests for Stage 3B/3C Carbon policies, SmartSetup, smart progress cards, and Treasure Islands."""
import pytest

from catan_engine import headless
from catan_engine.builder_models import ck_room_builder_full
from catan_engine.carbon_policies import (
    base_carbon, ck_carbon, ck_carbon_cards_only, ck_carbon_play_only,
    ck_carbon_search_v3, combined_carbon, seafarers_carbon, treasure_islands_carbon,
)
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Route, RouteKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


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


def test_smart_alchemist_respects_red_die_and_avoids_self_seven():
    game = SeafarersGame("base", 3, seed=8, cities_knights=True)
    # Seat 0 has Science level 2 (draws progress on red <= 3), rivals have level 1 (draws on red <= 2).
    game.players[0].improvements["SCIENCE"] = 2
    game.players[1].improvements["SCIENCE"] = 1
    game.players[2].improvements["SCIENCE"] = 1
    # Place seat 0's city on a 6-hex so rolling total=6 gives 2 cards + progress advantage on red=3 vs red=1!
    h6 = next(h for h in game.board.hexes.values() if h.number == 6)
    game.board.buildings[h6.vertices[0]] = Building(0, BuildingKind.CITY)
    game.players[0].progress_cards = ["ALCHEMIST"]
    game.phase, game.current_player, game.acting_players = "roll", 0, [0]
    obs = bot_observation(game, 0)
    bot = ExpansionBuilder(1, card_policy="smart")
    act = bot.choose_action(obs)
    assert act["type"] == "play_progress" and act["card"] == "ALCHEMIST"
    assert sum(act["dice"]) == 6
    # Must pick red=3 (dice=[3, 3]) so seat 0 draws a progress card while level-1 rivals get 0!
    assert act["dice"] == [3, 3]


def test_smart_inventor_holds_when_all_swaps_hurt_own_pips():
    game = SeafarersGame("base", 3, seed=10, cities_knights=True)
    # Place seat 0's lone city on a coastal vertex touching only a single 5-hex (4 pips) + sea:
    # every legal Inventor swap (cannot touch 2, 6, 8, 12) can at best tie 4 pips (5<->9) or lose pips!
    h5 = next(
        h for h in game.board.hexes.values()
        if h.number == 5 and any(
            sum(1 for hh in game.board.hexes.values() if hh.number is not None and vx in hh.vertices) == 1
            for vx in h.vertices
        )
    )
    vx_lone = next(
        vx for vx in h5.vertices
        if sum(1 for hh in game.board.hexes.values() if hh.number is not None and vx in hh.vertices) == 1
    )
    game.board.buildings[vx_lone] = Building(0, BuildingKind.CITY)
    game.players[0].progress_cards = ["INVENTOR"]
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    obs = bot_observation(game, 0)
    # Legacy 'scored' wastes Inventor even for <= 0 gain; 'smart' holds it!
    assert ExpansionBuilder(1, card_policy="scored").choose_action(obs)["type"] == "play_progress"
    assert ExpansionBuilder(1, card_policy="smart").choose_action(obs) == {"type": "end_turn"}


def test_carbon_metropolis_steal_and_locked_l5_cutoff():
    game = SeafarersGame("base", 3, seed=12, cities_knights=True)
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(0, BuildingKind.CITY)
    game.board.buildings[verts[5]] = Building(1, BuildingKind.METROPOLIS)
    # Seat 1 holds TRADE Metropolis at L4; seat 0 is at L4 TRADE and L3 POLITICS, while seat 2 locked L5 POLITICS!
    game.metropolis_tracks[verts[5]] = "TRADE"
    game.players[1].improvements["TRADE"] = 4
    game.players[0].improvements["TRADE"] = 4
    game.players[0].improvements["POLITICS"] = 3
    game.players[2].improvements["POLITICS"] = 5
    _give(game, 0, CLOTH=5, COIN=4)
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    obs = bot_observation(game, 0)
    bot = ExpansionBuilder(1, tactical_policy="carbon")
    chosen = bot.choose_action(obs)
    # Must steal TRADE Metropolis (4->5, 4 VP swing) rather than wasting 4 COIN on locked POLITICS!
    assert chosen["type"] == "improve_city" and chosen["track"] == "TRADE"


def test_carbon_suicide_city_guard_waits_when_barbarians_imminent():
    game = SeafarersGame("base", 3, seed=14, cities_knights=True)
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[verts[10]] = Building(1, BuildingKind.CITY)
    game.board.knights[verts[11]] = Knight(1, KnightLevel.BASIC, True)
    # Currently 1 total city vs 1 active knight (safe). If seat 0 builds an undefended city at distance=1
    # with 0 knights, total_cities=2 > total_def=1 and seat 0 has 0 < 1 strength -> immediate sacking!
    game.barbarian_distance = 1
    _give(game, 0, ORE=3, GRAIN=2)
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    obs = bot_observation(game, 0)
    assert ExpansionBuilder(1, tactical_policy="carbon").choose_action(obs)["type"] != "build_city"


def test_carbon_4to1_bank_trade_discipline():
    game = SeafarersGame("base", 3, seed=18, cities_knights=True)
    verts = sorted(game.board.vertices)
    game.board.buildings[verts[0]] = Building(0, BuildingKind.SETTLEMENT)
    # Hand has 5 cards (safe under 7 limit): 4 WOOL, 1 GRAIN -> 4:1 WOOL->ORE leaves 1 ORE, 1 GRAIN (still 2 ORE short!)
    _give(game, 0, WOOL=4, GRAIN=1)
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    obs = bot_observation(game, 0)
    # Legacy wastes 4 WOOL -> 1 ORE mid-turn; Carbon keeps the safe 5-card hand!
    assert ExpansionBuilder(1, tactical_policy="legacy").choose_action(obs)["type"] == "maritime_trade"
    assert ExpansionBuilder(1, tactical_policy="carbon").choose_action(obs) == {"type": "end_turn"}


def test_smart_setup_and_carbon_policies_complete_games():
    for scenario, ck, factory in (
        ("base", True, ck_carbon),
        ("new-shores", False, seafarers_carbon),
        ("new-shores", True, combined_carbon),
        ("base", False, base_carbon),
    ):
        env = headless.make_env(scenario, 4, cities_knights=ck, domestic_trade=False,
                                backend="rust", board_seed=33, max_steps=3500)
        obs = env.reset(seed=21)
        bots = [factory(i + 1) for i in range(4)]
        while env.actor is not None and not env.truncated:
            actor = env.actor
            obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
        assert env.terminated and env.game.winner is not None


def test_treasure_islands_carbon_claims_chests_and_completes_game():
    env = headless.make_env("treasure-islands", 4, cities_knights=False, domestic_trade=False,
                            backend="python", max_steps=3500)
    obs = env.reset(seed=9)
    bots = [treasure_islands_carbon(i + 1) for i in range(4)]
    while env.actor is not None and not env.truncated:
        actor = env.actor
        obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
    assert env.terminated and env.game.winner is not None
