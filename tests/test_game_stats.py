"""Box-score analyzer: exact ledger attribution, the production identity, and record adapters."""
from __future__ import annotations

from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from catan_engine import game_stats as gs
from catan_engine.model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Route, RouteKind, Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import TERRAIN_RESOURCE, SeafarersGame

SRC = Path(__file__).resolve().parents[1] / "src"
SETTLEMENT, CITY = BuildingKind.SETTLEMENT, BuildingKind.CITY


def _native_built() -> bool:
    try:
        from catan_engine import _catan_native  # noqa: F401
        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(not _native_built(), reason="native backend not built")


# ---------- helpers ----------

def position(scenario="base", players=3, *, ck=False, seed=1, phase="roll"):
    """An empty board at the current player's roll (or action) phase, setup skipped."""
    game = SeafarersGame(scenario, players, seed=seed, cities_knights=ck)
    game.phase, game.current_player, game.acting_players = phase, 0, [0]
    game.normal_turn_player = 0
    game.setup_index = len(game.setup_order)
    game.turn = 10
    return game


def land(game, *, number=None, terrain=None, exclude=()):
    for hex_ in sorted(game.board.hexes.values(), key=lambda h: h.id):
        if (hex_.id in exclude or hex_.terrain in (Terrain.SEA, Terrain.DESERT) or hex_.number is None
                or (number is not None and hex_.number != number)
                or (terrain is not None and hex_.terrain is not terrain)):
            continue
        return hex_
    raise LookupError("no such hex")


def private_vertices(game, hex_, *, avoid=(), numbers=()):
    """Vertices of hex_ where no other hex has its number (or ``numbers``): rolls pay only from hex_."""
    result = []
    for vertex in hex_.vertices:
        others = [h for h in game.board.hexes.values() if vertex in h.vertices and h.id != hex_.id]
        if vertex not in avoid and vertex not in game.board.buildings and all(
                h.number != hex_.number and h.number not in numbers for h in others):
            result.append(vertex)
    assert result, "test board has no private vertex"
    return result


def roll(player, total, event=None):
    first = min(6, total - 1)
    return {"player": player, "roll": [first, total - first], **({"event": event} if event else {})}


def act(player, **action):
    return {"player": player, "action": action}


def entries(box, **match):
    return [{k: e[k] for k in ("source", "target", "material", "count", "cause", "episode", "step", "detail")}
            for e in box["ledger"] if all(e[k] == v for k, v in match.items())]


def assert_exact(box):
    assert box["status"] == "ok", box.get("reason")
    game = box["game"]
    assert game["unattributed_cards"] == 0, game.get("unattributed_examples")
    assert game["bank_unattributed_cards"] == 0
    assert game["waterfall_mismatches"] == 0, game.get("mismatch_examples")
    assert game["reconciled"]
    for seat in box["seats"]:
        flow = seat["flow"]
        for name in gs.NAMES:
            gained = sum(materials.get(name, 0) for materials in flow["in"].values())
            lost = sum(materials.get(name, 0) for materials in flow["out"].values())
            assert flow["initial_hand"].get(name, 0) + gained - lost == flow["final_hand"].get(name, 0)
        waterfall = seat["dice"]["waterfall"]
        assert waterfall["nominal"] == waterfall["blocked"] + waterfall["shortage"] + waterfall["produced"]
        assert waterfall["produced"] == flow["totals"]["produced"]
    return box


def play(scenario, players, *, ck=False, seed=0, max_steps=900, backend="python", **options):
    if backend == "rust":
        from catan_engine.rust_backend import RustSeafarersEnv
        env = RustSeafarersEnv(scenario, players, max_steps, cities_knights=ck, fast=True, **options)
    else:
        env = SeafarersEnv(scenario, players, max_steps, cities_knights=ck, fast=True, **options)
    observation = env.reset(seed=seed)
    policies = [RandomPolicy(seed * 101 + seat, favor_building=seat % 2 == 0) for seat in range(players)]
    while env.actor is not None:
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    return env


# ---------- reconciliation across rulesets ----------

@pytest.mark.parametrize("scenario,players,ck,seed", [
    ("base", 3, False, 0), ("base", 4, False, 1), ("new-shores", 3, False, 2), ("new-shores", 4, False, 3),
    ("fog-islands", 4, False, 4), ("base", 3, True, 5), ("base", 4, True, 6), ("new-shores", 4, True, 7),
    ("oceania", 3, True, 8), ("base", 5, False, 9), ("four-islands", 6, True, 10)])
def test_every_card_movement_has_exactly_one_cause(scenario, players, ck, seed):
    env = play(scenario, players, ck=ck, seed=seed, max_steps=700 if ck else 1200)
    box = assert_exact(gs.analyze(gs.record_from_replay(env.replay_record()), ledger=True))
    assert "fingerprint" in box["verified"]  # the replay reproduced the exact engine state
    assert box["labels"] == [f"seat-{i}" for i in range(players)]
    assert sum(e["count"] for e in box["ledger"] if e["cause"] == "unattributed") == 0
    assert box["game"]["steps"] == env.steps and box["game"]["rolls"] == sum(env.game.roll_counts.values())
    assert sum(box["game"]["dice_histogram"].values()) == box["game"]["rolls"]
    for seat in box["seats"]:
        assert sum(seat["vp_sources"].values()) == seat["outcome"]["vp"] == env.game._score(seat["seat"], True)


def test_the_reconciliation_check_is_not_vacuous(monkeypatch):
    game = position()
    game.players[1].resources.update({Resource.BRICK: 5, Resource.LUMBER: 4})
    decisions = [roll(0, 7), act(1, type="discard", resources={"BRICK": 2, "LUMBER": 2})]
    monkeypatch.setattr(gs._Analysis, "_attribute_action", lambda self, *args: None)
    box = gs.analyze_position(game, decisions)
    assert box["game"]["unattributed_cards"] == 4 and box["game"]["bank_unattributed_cards"] == 4
    assert box["game"]["unattributed_examples"][0]["action"] == "discard"


# ---------- production matrix ----------

def test_robber_blocks_rolls_and_cards_separately_from_production():
    game = position()
    blocked = land(game, number=8)
    other = land(game, number=8, exclude={blocked.id})
    v0, v1 = private_vertices(game, blocked)[:2]
    w = private_vertices(game, other, avoid={v0, v1})[0]
    game.board.buildings.update({v0: Building(0, SETTLEMENT), v1: Building(1, CITY), w: Building(0, SETTLEMENT)})
    game.board.robber_hex = blocked.id
    box = assert_exact(gs.analyze_position(game, [roll(0, 8)]))
    lost, paid = TERRAIN_RESOURCE[blocked.terrain].name, TERRAIN_RESOURCE[other.terrain].name
    seat0, seat1 = box["seats"][0], box["seats"][1]
    assert seat0["blocking"]["blocked_rolls"] == 1 and seat0["blocking"]["cards_blocked"] == {lost: 1}
    assert seat1["blocking"]["blocked_rolls"] == 1 and seat1["blocking"]["cards_blocked"] == {lost: 2}
    assert seat0["blocking"]["roll_opportunities_exposed"] == seat1["blocking"]["roll_opportunities_exposed"] == 1
    assert box["seats"][2]["blocking"]["roll_opportunities_exposed"] == 0
    assert entries(box, cause="production") == [{"source": "bank", "target": 0, "material": paid, "count": 1,
                                                 "cause": "production", "episode": "roll-0", "step": 0,
                                                 "detail": None}]
    expected = sum(gs.pips(h.number) for v in (v0, w) for h in game.board.hexes.values()
                   if v in h.vertices and h.terrain in TERRAIN_RESOURCE) / 36  # every hex the settlements touch
    assert seat0["dice"]["waterfall"] == {"expected": round(expected, 3), "nominal": 2, "blocked": 1,
                                          "shortage": 0, "produced": 1}
    assert seat0["dice"]["luck"] == round(2 / expected, 4)
    assert seat1["dice"]["zero_production_rolls"] == 1 and seat0["dice"]["zero_production_rolls"] == 0


def test_bank_shortage_pays_a_sole_claimant_the_remainder():
    game = position()
    hex_ = land(game, number=6)
    resource = TERRAIN_RESOURCE[hex_.terrain]
    game.board.buildings[private_vertices(game, hex_)[0]] = Building(0, CITY)
    game.bank[resource] = 1
    box = assert_exact(gs.analyze_position(game, [roll(0, 6)]))
    seat = box["seats"][0]
    assert seat["dice"]["waterfall"] | {"expected": 0} == {"expected": 0, "nominal": 2, "blocked": 0,
                                                          "shortage": 1, "produced": 1}
    assert seat["blocking"]["shortage_misses"] == 1
    assert seat["blocking"]["cards_missed_shortage"] == {resource.name: 1}
    assert seat["blocking"]["shortage_by_bank"] == {"resources": 1, "commodities": 0, "gold": 0}


def test_bank_shortage_pays_nobody_when_several_claim():
    game = position()
    hex_ = land(game, number=6)
    resource = TERRAIN_RESOURCE[hex_.terrain]
    a, b = private_vertices(game, hex_)[:2]
    game.board.buildings.update({a: Building(0, SETTLEMENT), b: Building(1, SETTLEMENT)})
    game.bank[resource] = 1
    box = assert_exact(gs.analyze_position(game, [roll(0, 6)]))
    assert not entries(box, cause="production")
    for seat in box["seats"][:2]:
        assert seat["dice"]["waterfall"]["shortage"] == 1 and seat["dice"]["waterfall"]["produced"] == 0
        assert seat["blocking"]["cards_missed_shortage"] == {resource.name: 1}


def test_ck_cities_pay_commodities_from_a_separate_bank():
    game = position(ck=True)
    mountain = land(game, terrain=Terrain.MOUNTAINS)
    hills = next(h for h in game.board.hexes.values() if h.terrain is Terrain.HILLS and h.number != mountain.number)
    numbers = (mountain.number, hills.number)
    game.board.buildings[private_vertices(game, mountain, numbers=numbers)[0]] = Building(0, CITY)
    game.board.buildings[private_vertices(game, hills, numbers=numbers)[0]] = Building(1, CITY)
    game.commodity_bank[Commodity.COIN] = 0
    decisions = [roll(0, mountain.number, "TRADE"), act(0, type="end_turn"), roll(1, hills.number, "TRADE")]
    box = assert_exact(gs.analyze_position(game, decisions))
    seat0, seat1 = box["seats"][:2]
    assert seat0["dice"]["nominal_by_material"] == {"ORE": 1, "COIN": 1}
    assert seat0["dice"]["produced_by_material"] == {"ORE": 1}
    assert seat0["blocking"]["shortage_by_bank"] == {"resources": 0, "commodities": 1, "gold": 0}
    assert seat1["dice"]["produced_by_material"] == {"BRICK": 2}  # hills cities pay two resources


def test_the_pirate_never_blocks_production():
    game = position("new-shores", 4)
    for hex_ in sorted(game.board.hexes.values(), key=lambda h: h.id):
        if hex_.terrain in TERRAIN_RESOURCE and hex_.number:
            seas = [s for s in game.board.hexes.values() if s.terrain is Terrain.SEA
                    and len(set(s.vertices) & set(hex_.vertices)) == 2]
            if seas:
                break
    vertex = private_vertices(game, hex_)[0]
    game.board.buildings[vertex] = Building(0, SETTLEMENT)
    game.board.pirate_hex = seas[0].id
    box = assert_exact(gs.analyze_position(game, [roll(0, hex_.number)]))
    assert box["seats"][0]["dice"]["waterfall"]["blocked"] == 0
    assert box["seats"][0]["dice"]["waterfall"]["produced"] == 1


def test_dice_gold_is_production_and_resolves_in_the_roll_episode():
    game = position("new-shores", 4)
    gold = land(game, terrain=Terrain.GOLD)
    game.board.buildings[private_vertices(game, gold)[0]] = Building(0, SETTLEMENT)
    box = assert_exact(gs.analyze_position(game, [roll(0, gold.number), act(0, type="choose_gold", resources=["ORE"])]))
    assert entries(box, cause="production_gold") == [{"source": "bank", "target": 0, "material": "ORE", "count": 1,
                                                      "cause": "production_gold", "episode": "roll-0", "step": 1,
                                                      "detail": None}]
    seat = box["seats"][0]
    assert seat["dice"]["nominal_by_material"] == {"GOLD": 1} == seat["dice"]["produced_by_material"]
    assert seat["dice"]["gold"] == {"entitled": {"production": 1}, "received": {"production": 1}, "missed": {}}


def test_competing_gold_claimants_and_an_empty_bank_miss_gold():
    game = position("new-shores", 4)
    gold = land(game, terrain=Terrain.GOLD)
    a, b = private_vertices(game, gold)[:2]
    game.board.buildings.update({a: Building(0, SETTLEMENT), b: Building(1, SETTLEMENT)})
    for resource in game.bank:
        game.bank[resource] = 0
    game.bank[Resource.ORE] = 1
    box = assert_exact(gs.analyze_position(game, [roll(0, gold.number), act(0, type="choose_gold", resources=["ORE"])]))
    assert box["seats"][0]["dice"]["waterfall"]["produced"] == 1
    loser = box["seats"][1]
    assert loser["dice"]["waterfall"]["shortage"] == 1 and loser["dice"]["gold"]["missed"] == {"production": 1}
    assert loser["blocking"]["shortage_by_bank"]["gold"] == 1
    game.bank[Resource.ORE] = 0  # bank already empty when the dice pay: no choice step at all
    empty = assert_exact(gs.analyze_position(game, [roll(0, gold.number)]))
    assert [s["dice"]["waterfall"]["shortage"] for s in empty["seats"][:2]] == [1, 1]


def test_fog_discovery_gold_is_not_production():
    game = position("fog-islands", 3, phase="action")
    fog = game.board.hexes[sorted(game.fog_truth)[0]]
    edge = next(e for e in sorted(game.board.edges.values(), key=lambda e: e.id)
                if e.a in fog.vertices and e.b in fog.vertices and RouteKind.SHIP in e.allows
                and e.id not in game.board.pirate_blocked_edges())
    touched = [h for h in sorted(game.fog_truth) if {edge.a, edge.b} & set(game.board.hexes[h].vertices)]
    for hex_id in touched:
        game.fog_truth[hex_id] = (Terrain.GOLD, None)
    game.board.buildings[edge.a] = Building(0, SETTLEMENT)
    game.players[0].resources.update({Resource.LUMBER: 1, Resource.WOOL: 1})
    decisions = [act(0, type="build_route", edge=edge.id, kind="SHIP"),
                 act(0, type="choose_gold", resources=["BRICK"] * len(touched))]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert {(e["cause"], e["material"], e["step"]) for e in entries(box, target="bank")} == {
        ("build_ship", "LUMBER", 0), ("build_ship", "WOOL", 0)}
    found = entries(box, cause="discovery_gold")
    assert sum(e["count"] for e in found) == len(touched) and {e["episode"] for e in found} == {"step-0"}
    seat = box["seats"][0]
    assert seat["dice"]["waterfall"]["produced"] == 0 and seat["flow"]["totals"]["produced"] == 0
    assert seat["dice"]["gold"]["entitled"] == {"discovery": len(touched)}
    assert seat["building"]["fog_revealed"] == len(touched) and seat["building"]["counts"]["ship"] == 1


# ---------- Cities & Knights causal chains ----------

def test_barbarian_city_loss_happens_before_the_postponed_production():
    game = position(ck=True)
    fields = land(game, terrain=Terrain.FIELDS)
    vertex = private_vertices(game, fields)[0]
    game.board.buildings[vertex] = Building(0, CITY)
    game.barbarian_distance = 1
    box = assert_exact(gs.analyze_position(game, [roll(0, fields.number, "BARBARIAN"),
                                                  act(0, type="choose_city_loss", vertex=vertex)]))
    assert entries(box, cause="production") == [{"source": "bank", "target": 0, "material": "GRAIN", "count": 1,
                                                 "cause": "production", "episode": "roll-0", "step": 1,
                                                 "detail": None}]
    seat = box["seats"][0]
    touching = [h for h in game.board.hexes.values() if vertex in h.vertices and h.terrain in TERRAIN_RESOURCE]
    # A C&K city collects two cards on every terrain (resource + commodity on forest, pasture, mountains).
    assert seat["dice"]["waterfall"]["expected"] == round(2 * sum(gs.pips(h.number) for h in touching) / 36, 3)
    assert seat["dice"]["waterfall"]["nominal"] == 1  # a settlement when it produced
    assert seat["cards"]["cities_lost"] == 1 and seat["cards"]["city_loss_exposure"] == 1
    assert box["game"]["barbarian_attacks"][0]["catan_won"] is False


def test_progress_draw_then_forced_discard_postpones_production():
    game = position(ck=True)
    hex_ = land(game, number=6)
    game.board.buildings[private_vertices(game, hex_)[0]] = Building(0, SETTLEMENT)
    game.players[1].improvements["POLITICS"] = 1
    game.players[1].progress_cards = ["SPY", "BISHOP", "DIPLOMAT", "WARLORD"]
    game.progress_decks["POLITICS"] = ["DESERTER"] + game.progress_decks["POLITICS"]
    decisions = [{"player": 0, "roll": [1, 5], "event": "POLITICS"}, act(1, type="discard_progress", card="SPY")]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert [(e["step"], e["episode"]) for e in entries(box, cause="production")] == [(1, "roll-0")]
    cards = box["seats"][1]["cards"]
    assert cards["event_die"] == {"draw_opportunities": 1, "draws_expected": round(2 / 6, 3), "draws": 1,
                                  "defender_tie_draws": 0}
    assert cards["progress_drawn"] == {"POLITICS": 1} and cards["progress_discarded"] == {"SPY": 1}


def test_tied_defenders_choose_progress_cards_before_production():
    game = position(ck=True)
    fields = land(game, terrain=Terrain.FIELDS)
    mine = private_vertices(game, fields)[0]
    free = [v for v in sorted(game.board.vertices) if v not in fields.vertices]
    game.board.buildings.update({mine: Building(0, CITY), free[0]: Building(1, CITY)})
    game.board.knights.update({free[10]: Knight(0, KnightLevel.BASIC, True), free[20]: Knight(1, KnightLevel.BASIC, True)})
    game.barbarian_distance = 1
    decisions = [roll(0, fields.number, "BARBARIAN"), act(0, type="choose_progress", track="SCIENCE"),
                 act(1, type="choose_progress", track="TRADE")]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert [(e["step"], e["episode"], e["count"]) for e in entries(box, cause="production")] == [(2, "roll-0", 2)]
    for seat in box["seats"][:2]:
        assert seat["cards"]["event_die"]["defender_tie_draws"] == 1 and seat["cards"]["barbarian_defence"] == 1
        assert seat["cards"]["defender_awards"] == 0
    assert box["game"]["barbarian_attacks"][0]["catan_won"] is True


def test_alchemist_is_a_card_play_and_a_chosen_roll():
    game = position(ck=True)
    hex_ = land(game, number=8)
    game.board.buildings[private_vertices(game, hex_)[0]] = Building(0, SETTLEMENT)
    game.players[0].progress_cards = ["ALCHEMIST"]
    box = assert_exact(gs.analyze_position(game, [act(0, type="play_progress", card="ALCHEMIST", dice=[3, 5])]))
    assert [(e["episode"], e["cause"]) for e in entries(box, target=0)] == [("roll-0", "production")]
    seat = box["seats"][0]
    assert seat["dice"]["chosen_rolls"] == 1 and seat["cards"]["progress_played"] == {"ALCHEMIST": 1}
    assert seat["outcome"]["own_turns"] == 1


def test_aqueduct_is_its_own_cause_after_dice_gold():
    game = position("new-shores", 4, ck=True)
    gold = land(game, terrain=Terrain.GOLD)
    game.board.buildings[private_vertices(game, gold)[0]] = Building(0, SETTLEMENT)
    game.players[1].improvements["SCIENCE"] = 3
    decisions = [roll(0, gold.number, "TRADE"), act(0, type="choose_gold", resources=["ORE"]),
                 act(1, type="choose_aqueduct", resource="BRICK")]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert [(e["cause"], e["target"], e["step"], e["episode"]) for e in entries(box, source="bank")] == [
        ("production_gold", 0, 1, "roll-0"), ("aqueduct", 1, 2, "roll-0")]
    aqueduct = box["seats"][1]
    assert aqueduct["dice"]["waterfall"]["produced"] == 0 and aqueduct["flow"]["totals"]["bank_created"] == 1


def test_seven_before_the_first_attack_discards_but_moves_no_robber():
    game = position(ck=True)
    game.players[1].resources.update({Resource.BRICK: 9})
    robber = game.board.robber_hex
    box = assert_exact(gs.analyze_position(game, [roll(0, 7, "TRADE"),
                                                  act(1, type="discard", resources={"BRICK": 4})]))
    assert [(e["cause"], e["episode"]) for e in entries(box, source=1)] == [("discard", "roll-0")]
    assert all(seat["transfers"]["robber_moves"] == 0 for seat in box["seats"]) and robber is not None


# ---------- card effects, theft and trades ----------

def test_monopoly_is_a_gross_coercive_transfer_per_victim():
    game = position(phase="action")
    game.players[0].development = ["MONOPOLY"]
    game.players[1].resources.update({Resource.ORE: 3, Resource.GRAIN: 1})
    game.players[2].resources.update({Resource.ORE: 2})
    box = assert_exact(gs.analyze_position(game, [act(0, type="play_development", card="MONOPOLY", resource="ORE")]))
    assert {(e["source"], e["count"], e["episode"]) for e in entries(box, cause="monopoly")} == {
        (1, 3, "card-0-MONOPOLY"), (2, 2, "card-0-MONOPOLY")}
    assert box["seats"][0]["transfers"]["coercive"] == {"monopoly": {"gained": 5, "lost": 0}}
    assert box["seats"][1]["flow"]["totals"]["forced_loss"] == 3
    assert box["seats"][0]["flow"]["totals"]["bank_created"] == 0


def test_year_of_plenty_comes_from_the_bank():
    game = position(phase="action")
    game.players[0].development = ["YEAR_OF_PLENTY"]
    box = assert_exact(gs.analyze_position(game, [act(0, type="play_development", card="YEAR_OF_PLENTY",
                                                      resources=["BRICK", "ORE"])]))
    assert {(e["source"], e["material"]) for e in entries(box, cause="year_of_plenty")} == {
        ("bank", "BRICK"), ("bank", "ORE")}
    assert box["seats"][0]["flow"]["totals"]["bank_created"] == 2


def test_discards_on_seven_belong_to_the_roll():
    game = position()
    game.players[1].resources.update({Resource.BRICK: 5, Resource.LUMBER: 4})
    box = assert_exact(gs.analyze_position(game, [roll(0, 7), act(1, type="discard",
                                                                  resources={"BRICK": 2, "LUMBER": 2})]))
    assert {(e["material"], e["count"], e["target"], e["episode"]) for e in entries(box, cause="discard")} == {
        ("BRICK", 2, "bank", "roll-0"), ("LUMBER", 2, "bank", "roll-0")}
    assert box["seats"][1]["transfers"]["forced_discards"] == {"discard": 4}


def test_robber_and_knight_steals_name_their_origin():
    game = position()
    first = land(game, number=6)
    second = land(game, number=8)
    game.board.buildings[private_vertices(game, first)[0]] = Building(1, SETTLEMENT)
    game.board.buildings[private_vertices(game, second)[0]] = Building(1, SETTLEMENT)
    game.players[1].resources[Resource.WOOL] = 2
    game.players[0].development = ["KNIGHT"]
    decisions = [roll(0, 7), act(0, type="move_token", token="robber", hex=first.id), act(0, type="steal", victim=1),
                 act(0, type="play_development", card="KNIGHT"),
                 act(0, type="move_token", token="robber", hex=second.id), act(0, type="steal", victim=1)]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert [(e["source"], e["target"], e["material"], e["detail"], e["episode"])
            for e in entries(box, cause="steal_robber")] == [
        (1, 0, "WOOL", "seven", "roll-0"), (1, 0, "WOOL", "knight_card", "card-3-KNIGHT")]
    assert box["seats"][0]["transfers"]["random_theft"] == {"robber": {"made": 2}}
    assert box["seats"][1]["blocking"]["robber_placed_on_you"] == 2
    assert box["seats"][0]["transfers"]["robber_moves"] == 2


def test_bishop_places_the_robber_once_and_steals_from_every_victim():
    game = position(ck=True, phase="action")
    game.barbarians_have_attacked = True
    hex_ = land(game, number=6)
    a, b = private_vertices(game, hex_)[:2]
    game.board.buildings.update({a: Building(1, SETTLEMENT), b: Building(2, SETTLEMENT)})
    game.players[1].resources[Resource.ORE] = 1
    game.players[2].commodities[Commodity.PAPER] = 1
    game.players[0].progress_cards = ["BISHOP"]
    box = assert_exact(gs.analyze_position(game, [act(0, type="play_progress", card="BISHOP", hex=hex_.id)]))
    assert {(e["source"], e["material"], e["detail"]) for e in entries(box, cause="steal_bishop")} == {
        (1, "ORE", "bishop"), (2, "PAPER", "bishop")}
    assert box["seats"][0]["transfers"]["robber_moves"] == 1
    assert [s["blocking"]["robber_placed_on_you"] for s in box["seats"]] == [0, 1, 1]


def test_commercial_harbor_exchange_is_credited_to_the_card_owner():
    game = position(ck=True, phase="action")
    game.players[0].progress_cards = ["COMMERCIAL_HARBOR"]
    game.players[0].resources[Resource.BRICK] = 1
    game.players[1].commodities[Commodity.COIN] = 1
    decisions = [act(0, type="play_progress", card="COMMERCIAL_HARBOR"),
                 {"player": 0, "action": {"type": "commercial_harbor_offer", "player": 1, "resource": "BRICK"}},
                 act(1, type="progress_choice", commodity="COIN")]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert {(e["source"], e["target"], e["material"], e["episode"]) for e in entries(box, cause="commercial_harbor")} == {
        (0, 1, "BRICK", "card-0-COMMERCIAL_HARBOR"), (1, 0, "COIN", "card-0-COMMERCIAL_HARBOR")}
    assert box["seats"][0]["trading"]["harbor_exchanges"] == 1 and box["seats"][1]["trading"]["harbor_exchanges"] == 1


def test_wedding_gifts_come_from_richer_players_to_the_card_owner():
    game = position(ck=True, phase="action")
    hex_ = land(game, number=6)
    game.board.buildings[private_vertices(game, hex_)[0]] = Building(1, SETTLEMENT)
    game.players[1].resources[Resource.ORE] = 3
    game.players[0].progress_cards = ["WEDDING"]
    decisions = [act(0, type="play_progress", card="WEDDING"),
                 act(1, type="progress_choice", choice="give", count=2, cards={"ORE": 2})]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert entries(box, cause="wedding") == [{"source": 1, "target": 0, "material": "ORE", "count": 2,
                                              "cause": "wedding", "episode": "card-0-WEDDING", "step": 1,
                                              "detail": None}]
    assert box["seats"][1]["transfers"]["coercive"] == {"wedding": {"gained": 0, "lost": 2}}


def test_bank_trades_by_rate_with_discount():
    game = position(phase="action")
    generic = next(p for p in game.scenario.ports if p.resource is None)
    ore = next(p for p in game.scenario.ports if p.resource is Resource.ORE)
    game.board.buildings.update({generic.vertices[0]: Building(0, SETTLEMENT), ore.vertices[0]: Building(0, SETTLEMENT)})
    game.players[0].resources.update({Resource.BRICK: 3, Resource.ORE: 2})
    game.players[1].resources[Resource.WOOL] = 8
    decisions = [act(0, type="maritime_trade", give="BRICK", get="GRAIN", ratio=3),
                 act(0, type="maritime_trade", give="ORE", get="GRAIN", ratio=2), act(0, type="end_turn"),
                 roll(1, 2), act(1, type="maritime_trade", give="WOOL", get="ORE", ratio=4, count=2)]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert box["seats"][0]["trading"]["bank_by_rate"] == {
        "2:1 port": {"trades": 1, "given": 2, "received": 1, "discount_saved": 2},
        "3:1": {"trades": 1, "given": 3, "received": 1, "discount_saved": 1}}
    assert box["seats"][1]["trading"]["bank_by_rate"] == {
        "4:1": {"trades": 1, "given": 8, "received": 2, "discount_saved": 0}}
    assert box["seats"][0]["outcome"]["idle_turns"] == 0


def test_player_trades_and_negotiation_counts():
    game = position(phase="action")
    game.players[0].resources[Resource.BRICK] = 2
    game.players[1].resources[Resource.ORE] = 1
    decisions = [act(0, type="propose_trade", to=1, give={"BRICK": 1}, receive={"ORE": 1}),
                 act(1, type="accept_trade", id=1),
                 act(0, type="propose_trade", to="all", give={"BRICK": 1}, receive={"WOOL": 1}),
                 act(1, type="reject_trade", id=2), act(2, type="reject_trade", id=2)]
    box = assert_exact(gs.analyze_position(game, decisions))
    assert {(e["source"], e["target"], e["material"], e["episode"]) for e in entries(box, cause="player_trade")} == {
        (0, 1, "BRICK", "step-0"), (1, 0, "ORE", "step-0")}
    assert box["seats"][0]["trading"]["player"] == {"offers_made": 2, "offers_accepted": 1, "offers_rejected": 1,
                                                    "offers_cancelled": 0, "responses_accepted": 0,
                                                    "responses_rejected": 0}
    assert box["seats"][2]["trading"]["player"]["responses_rejected"] == 1


# ---------- records, adapters and verification ----------

def test_python_replay_is_fingerprint_verified_and_tampering_is_unreproducible():
    env = play("base", 3, seed=11, max_steps=500)
    record = env.replay_record()
    box = gs.analyze(record)
    assert box["status"] == "ok" and "fingerprint" in box["verified"]
    assert gs.analyze({**record, "fingerprint": "0" * 64})["status"] == "unreproducible"
    decisions = [dict(d) for d in record["decisions"]]
    first_roll = next(i for i, d in enumerate(decisions) if d["action"]["type"] == "roll")
    decisions[first_roll] = {"player": decisions[first_roll]["player"], "action": {"type": "end_turn"}}
    broken = gs.analyze({**record, "decisions": decisions})
    assert broken["status"] == "unreproducible" and "seats" not in broken and "step" in broken["reason"]
    labelled = gs.analyze(gs.record_from_replay(record, expected={"winner": 2, "turns": -1}))
    assert labelled["status"] == "unreproducible" and "turns" in labelled["reason"]


def test_injected_rolls_replay_like_test_mode_dice():
    env = play("base", 3, seed=12, max_steps=60)
    decisions = list(env.replay_record()["decisions"])
    first_roll = next(i for i, d in enumerate(decisions) if d["action"]["type"] == "roll")
    record = gs.GameRecord(scenario="base", players=3, seed=12,
                           decisions=decisions[:first_roll] + [{"player": decisions[first_roll]["player"],
                                                                 "roll": [3, 3]}])
    box = assert_exact(gs.analyze(record))
    assert box["game"]["dice_histogram"]["6"] == 1 and sum(s["dice"]["chosen_rolls"] for s in box["seats"]) == 1


@needs_native
def test_native_replay_record_is_verified_natively_then_analyzed_in_python():
    env = play("new-shores", 3, seed=13, max_steps=500, backend="rust")
    record = env.replay_record()
    box = assert_exact(gs.analyze(record))
    assert {"native_fingerprint", "native.hands", "native.buildings", "native.true_scores"} <= set(box["verified"])
    decisions = [dict(d) for d in record["decisions"]]
    last_roll = max(i for i, d in enumerate(decisions) if d["action"]["type"] == "roll")
    decisions = decisions[:last_roll]  # a shorter game no longer matches the native fingerprint
    assert gs.analyze({**record, "decisions": decisions})["game"]["native_check"].startswith("native replay failed")


@needs_native
def test_trace_archive_uses_runner_conventions_and_native_state_hash(tmp_path):
    from catan_engine.rust_backend import RustGame
    env = play("new-shores", 4, seed=14, max_steps=700, domestic_trade=False)
    trace = [[d["player"], d["action"]] for d in env.replay_record()["decisions"]]
    native = RustGame(SeafarersGame("new-shores", 4, seed=14, domestic_trade=False))
    for player, action in trace:
        native.act(player, action)
    document = {"mode": "seafarers", "scenario": "new-shores", "ck": False, "seed": 14, "seat": 1, "arm": "focal",
                "lineup": ["rival", "focal", "rival", "rival"], "winner": env.game.winner,
                "cap": env.game.winner is None, "trace": trace, "turns": env.game.turn,
                "final_state_hash": hashlib.sha256(native.native.state().encode()).hexdigest(),
                "island_bonus": env.game.players[1].island_points}
    path = tmp_path / "game.json.gz"
    path.write_bytes(gzip.compress(json.dumps(document).encode()))
    [record] = gs.load_records(path)
    assert record.domestic_trade is False and record.engine == gs.NATIVE_ENGINE and record.labels == document["lineup"]
    box = assert_exact(gs.analyze(record))
    assert {"native_state_hash", "native.hands", "island_bonus", "winner", "turns"} <= set(box["verified"])
    stale = gs.analyze(gs.record_from_trace({**document, "final_state_hash": "0" * 64}))
    assert stale["status"] == "ok" and "differs" in stale["game"]["native_check"]
    assert gs.analyze(gs.record_from_trace({**document, "turns": document["turns"] + 1}))["status"] == "unreproducible"
    missing = {k: v for k, v in document.items() if k != "ck"}
    path.write_bytes(gzip.compress(json.dumps(missing).encode()))
    [failure] = gs.load_records(path)
    assert failure["status"] == "unsupported" and "ck" in failure["reason"]


def test_headless_rows_keep_their_rotated_seats_and_errors_are_excluded(tmp_path):
    from catan_engine.headless import play_game
    row = play_game(3, ["weighted", "random", "random"], rotation=1, scenario="base", max_steps=400,
                    keep_replay=True)
    record = gs.record_from_headless_row(row)
    assert record.labels == row["seats"] == ["random", "weighted", "random"]
    box = assert_exact(gs.analyze(record))
    assert {"fingerprint", "winner", "turns", "true_scores"} <= set(box["verified"])
    assert [s["label"] for s in box["seats"]] == row["seats"]
    errored = {**row, "outcome": "error", "error": {"type": "X"}}
    with pytest.raises(gs.Unsupported, match="errored"):
        gs.record_from_headless_row(errored)
    (tmp_path / "replays").mkdir()
    (tmp_path / "replays" / "a.json").write_text(json.dumps(row["replay"]))
    on_disk = {k: v for k, v in row.items() if k != "replay"} | {"replay_file": "replays/a.json"}
    stored = {k: v for k, v in row.items() if k != "replay"} | {"stats": {**box, "status": "ok"}}
    (tmp_path / "games.jsonl").write_text("\n".join(json.dumps(r) for r in (on_disk, errored | {"replay": None},
                                                                           stored)) + "\n")
    loaded = gs.load_records(tmp_path)
    assert isinstance(loaded[0], gs.GameRecord) and loaded[0].labels == row["seats"]
    assert loaded[1]["status"] == "unsupported" and loaded[2].get("stored") is True


def test_benchmark_sessions_use_manifest_seat_labels(tmp_path):
    from catan_engine.benchmark import run_episode
    factories = [RandomPolicy, lambda seed: RandomPolicy(seed, favor_building=True), RandomPolicy]
    run_episode("base", 3, 5, 200, factories, session_dir=tmp_path / "session")
    [record] = gs.load_records(tmp_path)
    assert record.adapter == "session" and record.labels == ["random", "weighted", "random"]
    box = gs.analyze(record)
    assert box["status"] == "ok" and {"fingerprint", "true_scores", "turns"} <= set(box["verified"])
    flat = tmp_path / "flat.json"
    flat.write_text((tmp_path / "session" / "replay.json").read_text())
    records = gs.dedupe(gs.load_records(tmp_path) + gs.load_records(tmp_path / "session"))
    assert len(records) == 1 and records[0].labels == ["random", "weighted", "random"]
    other_task = gs.record_from_replay(json.loads(flat.read_text()), labels=["a", "b", "c"], source="task-2")
    assert len(gs.dedupe([records[0], other_task])) == 2  # identical game, distinct archive entry
    report = gs.aggregate([gs.analyze(records[0]), gs.analyze(other_task)])
    assert report["checks"]["repeated_games"] == 1


def test_truncated_games_form_a_separate_censored_stratum():
    finished = gs.analyze(play("base", 3, seed=15, max_steps=3000).replay_record())
    capped = gs.analyze(play("base", 3, seed=16, max_steps=150).replay_record())
    assert finished["game"]["winner"] is not None and capped["game"]["truncated"]
    assert all(s["outcome"]["margin_to_winner"] is None for s in capped["seats"])
    report = gs.aggregate([finished, capped, {"status": "unreproducible", "reason": "x"}])
    assert report["status"] == {"ok": 2, "unreproducible": 1, "unsupported": 0, "error": 0}
    assert report["policies"]["seat-0"]["seat_games"] == 1 == report["truncated_policies"]["seat-0"]["seat_games"]
    assert sum(p["wins"] for p in report["policies"].values()) == 1
    assert sum(p["wins"] for p in report["truncated_policies"].values()) == 0
    text = gs.format_report(report)
    assert "truncated games" in text and "unreproducible 1" in text


def _copy_engine(tmp_path: Path) -> Path:
    root = tmp_path / "frozen"
    shutil.copytree(SRC / "catan_engine", root / "src" / "catan_engine",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return root


def test_engine_root_runs_in_an_isolated_subprocess_and_missing_hooks_are_unsupported(tmp_path):
    record = asdict(gs.record_from_replay(play("base", 3, seed=17, max_steps=300).replay_record()))
    root = _copy_engine(tmp_path)
    [box] = gs.analyze_with_engine_root([record], root)
    assert box["status"] == "ok" and "fingerprint" in box["verified"]
    seafarers = root / "src" / "catan_engine" / "seafarers.py"
    seafarers.write_text(seafarers.read_text() + "\ndel SeafarersGame._steal_random_material\n")
    [old] = gs.analyze_with_engine_root([record], root)
    assert old["status"] == "unsupported" and "hook targets" in old["reason"]


def test_cli_reports_status_counts_and_writes_json(tmp_path):
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    out = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "catan_engine.headless", "run", "--seed-range", "1:4", "--max-steps", "400",
                    "--workers", "1", "--output", str(out), "--save-replays"], check=True, env=env,
                   capture_output=True)
    (tmp_path / "junk.json").write_text("{}")
    result = subprocess.run([sys.executable, "-m", "catan_engine.game_stats", str(out), str(tmp_path / "junk.json"),
                             "--json", str(tmp_path / "report.json"), "--workers", "2"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok 3" in result.stdout and "unsupported 1" in result.stdout and "box score" in result.stdout
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["report"]["games"] == 4 and len(saved["games"]) == 4
    limited = subprocess.run([sys.executable, "-m", "catan_engine.game_stats", str(out), "--limit", "1",
                              "--workers", "1"], env=env, capture_output=True, text=True)
    assert "1 games" in limited.stdout


def test_vp_checkpoints_follow_complete_rounds():
    game = position()
    decisions = []
    for index in range(16):  # 5 complete rounds of 3 seats, then the first roll of round 6
        seat = index % 3
        decisions.append(roll(seat, 2))
        if index < 15:
            decisions.append(act(seat, type="end_turn"))
    game.board.buildings[next(iter(sorted(game.board.vertices)))] = Building(1, SETTLEMENT)
    box = assert_exact(gs.analyze_position(game, decisions))
    assert box["seats"][1]["outcome"]["vp_after_round"] == {"5": 1}
    assert gs.analyze_position(game, decisions[:-1])["seats"][1]["outcome"]["vp_after_round"] == {}


def test_each_metropolis_track_is_its_own_award():
    game = position(ck=True, phase="action")
    first, second = sorted(game.board.vertices)[0], sorted(game.board.vertices)[20]
    game.board.buildings.update({first: Building(0, CITY), second: Building(0, CITY)})
    player = game.players[0]
    player.improvements.update({"SCIENCE": 3, "TRADE": 3})
    player.commodities.update({Commodity.PAPER: 4, Commodity.CLOTH: 4})
    decisions = [act(0, type="improve_city", track="SCIENCE", vertex=first),
                 act(0, type="improve_city", track="TRADE", vertex=second)]
    box = assert_exact(gs.analyze_position(game, decisions))
    seat = box["seats"][0]
    assert seat["awards"] == {"metropolis_science": {"gained": 1, "lost": 0},
                              "metropolis_trade": {"gained": 1, "lost": 0}}
    assert seat["vp_sources"]["metropolises"] == 8 and seat["vp_sources"]["cities"] == 0
    assert {(e["material"], e["count"]) for e in entries(box, cause="improve_city")} == {("PAPER", 4), ("CLOTH", 4)}


def test_mode_layout_archives_and_their_containers(tmp_path):
    env = play("base", 3, ck=True, seed=18, max_steps=400, domestic_trade=False)
    trace = [[d["player"], d["action"]] for d in env.replay_record()["decisions"]]
    row = {"mode": "cities_knights", "seed": 18, "seat": 2, "kind": "mcts", "winner": env.game.winner,
           "truncated": env.game.winner is None, "turns": env.game.turn, "steps": len(trace), "trace": trace}
    (tmp_path / "eval-cities_knights-mcts.json.gz").write_bytes(gzip.compress(json.dumps([row, row]).encode()))
    (tmp_path / "train-cities_knights-1-0.json.gz").write_bytes(gzip.compress(json.dumps(
        {"before": {}, "after": {}, "games": [row]}).encode()))
    records = gs.dedupe(gs.load_records(tmp_path) + gs.load_records(str(tmp_path) + "/../" + tmp_path.name))
    assert len(records) == 3  # two eval rows and one training row; the aliased directory adds nothing
    assert all(r.scenario == "base" and r.cities_knights and r.players == 3 for r in records)
    assert records[0].labels == ["rival", "rival", "mcts"] and records[0].domestic_trade is False
    box = assert_exact(gs.analyze(records[0]))
    assert {"winner", "turns", "steps"} <= set(box["verified"])
    report = gs.aggregate([gs.analyze(r) for r in records])
    assert report["checks"]["repeated_games"] == 2
    assert gs.load_records(tmp_path / "eval-cities_knights-mcts.json.gz")[0].source.endswith("#0")
    unknown, bad_seat = {**row, "mode": "mystery"}, {**row, "seat": 3}
    (tmp_path / "eval-cities_knights-mcts.json.gz").write_bytes(gzip.compress(json.dumps([unknown, bad_seat]).encode()))
    failures = [r for r in gs.load_records(tmp_path) if isinstance(r, dict)]  # directory scans report them too
    assert [f["status"] for f in failures] == ["unsupported", "unsupported"]
    assert "mystery" in failures[0]["reason"] and "focal seat 3" in failures[1]["reason"]


def test_game_identity_includes_the_configuration():
    record = gs.record_from_replay(play("base", 3, seed=19, max_steps=120).replay_record())
    assert gs.dedupe([record, record]) == [record]
    other = gs.GameRecord(**{**asdict(record), "target_score": 6, "source": "x"})
    assert other.key() != record.key() and len(gs.dedupe([record, other])) == 2


# ---------- experiment records: board, placements, rounds, trade detail, phase mix, dice fairness ----------

def test_board_block_sums_pips_per_resource_on_the_shipped_board():
    box = assert_exact(gs.analyze_position(position(), []))
    board = box["game"]["board"]
    # Shipped base layout: forest 5,9,11,12; pasture 2,10,9,3; fields 6,8,4,8; hills 3,4,11; mountains 10,5,6.
    assert board["pips_by_resource"] == {"BRICK": 7, "LUMBER": 11, "WOOL": 10, "GRAIN": 18, "ORE": 12}
    assert board["board_seed"] is None and len(board["hexes"]) == 19 and len(board["ports"]) == 9
    assert board["robber_hex"] == next(h for h, terrain, _ in board["hexes"] if terrain == "DESERT")


def test_setup_picks_rank_among_legal_vertices_by_pips():
    game = SeafarersGame("base", 3, seed=1)  # shipped layout, setup not started
    for player in game.players:
        player.is_bot = False
    first = gs.analyze_position(game, [act(0, type="setup_settlement", vertex="v016")])
    route = next(a for a in deepcopy_game_after(game, "v016")._legal_actions(0) if a["type"] == "setup_route")
    box = assert_exact(gs.analyze_position(game, [act(0, type="setup_settlement", vertex="v016"),
                                                  act(0, **route), act(1, type="setup_settlement", vertex="v013")]))
    one, two = box["game"]["placements"]
    # v016 touches fields 4, mountains 6, pasture 9 (3+5+4 = 12 pips): the best of all 54 vertices.
    assert {k: one[k] for k in ("pick", "seat", "vertex", "pips", "rank", "candidates", "best_pips",
                                "grants_resources", "port")} == {
        "pick": 1, "seat": 0, "vertex": "v016", "pips": 12, "rank": 1, "candidates": 54, "best_pips": 12,
        "grants_resources": False, "port": None}
    assert [(h["terrain"], h["number"], h["pips"]) for h in one["hexes"]] == [
        ("FIELDS", 4, 3), ("MOUNTAINS", 6, 5), ("PASTURE", 9, 4)]
    # v013 (hills 3, forest 5, fields 8 = 11 pips) after v016 and its three neighbours are gone: 50 legal
    # vertices, of which v037, v044 and v045 (12 pips each) are strictly better, so rank 4.
    assert (two["pick"], two["seat"], two["pips"], two["rank"], two["candidates"], two["best_pips"]) == (
        2, 1, 11, 4, 50, 12)
    assert box["seats"][0]["placements"] == {"picks": [1], "pips": 12, "diversity": 3, "ports": [],
                                             "pips_by_resource": {"GRAIN": 3, "ORE": 5, "WOOL": 4}}
    assert first["game"]["placements"][0]["rank"] == 1


def deepcopy_game_after(game, vertex):
    from copy import deepcopy
    copy = deepcopy(game)
    copy.act(0, {"type": "setup_settlement", "vertex": vertex})
    return copy


def test_trade_detail_flags_trade_to_build_and_the_public_leader():
    game = position(phase="action")
    vertices = sorted(game.board.vertices)
    game.board.buildings.update({vertices[0]: Building(1, SETTLEMENT), vertices[10]: Building(1, SETTLEMENT),
                                 vertices[30]: Building(2, SETTLEMENT)})  # public VP: 0, 2, 1
    game.players[0].resources.update({Resource.BRICK: 6, Resource.WOOL: 1})
    game.players[1].resources[Resource.ORE] = 1
    game.players[2].resources[Resource.WOOL] = 1
    decisions = [act(0, type="propose_trade", to=1, give={"BRICK": 1}, receive={"ORE": 1}),
                 act(1, type="accept_trade", id=1),
                 act(0, type="maritime_trade", give="BRICK", get="GRAIN", ratio=4),
                 act(0, type="buy_development"),
                 act(0, type="propose_trade", to=2, give={"BRICK": 1}, receive={"WOOL": 1}),
                 act(2, type="accept_trade", id=2), act(0, type="end_turn")]
    box = assert_exact(gs.analyze_position(game, decisions))
    detail = box["seats"][0]["trading"]["detail"]
    assert [(t["partner"], t["role"], t["given"], t["received"], t["trade_to_build"], t["partner_was_leader"])
            for t in detail["player_trades"]] == [
        (1, "proposer", {"BRICK": 1}, {"ORE": 1}, True, True),     # bought a card later this turn; seat 1 leads
        (2, "proposer", {"BRICK": 1}, {"WOOL": 1}, False, False)]  # nothing bought afterwards
    assert detail["bank_trades"] == [{"step": 2, "turn": 10, "rate": "4:1", "given": {"BRICK": 4},
                                      "received": {"GRAIN": 1}, "trade_to_build": True}]
    assert detail["partners"] == {"1": {"trades": 1, "given": {"BRICK": 1}, "received": {"ORE": 1}},
                                  "2": {"trades": 1, "given": {"BRICK": 1}, "received": {"WOOL": 1}}}
    assert (detail["player_trade_to_build"], detail["player_trades_with_leader"], detail["bank_trade_to_build"]) == (
        1, 1, 1)
    responder = box["seats"][1]["trading"]["detail"]["player_trades"]
    # Seat 0 (0 VP) is not seat 1's leading opponent (seat 2 has 1 VP); the responder bought nothing.
    assert [(t["partner"], t["role"], t["trade_to_build"], t["partner_was_leader"]) for t in responder] == [
        (0, "responder", False, False)]


def test_round_snapshots_and_action_mix_by_game_third():
    game = position()
    decisions = []
    for index in range(16):  # 5 complete rounds of 3 seats, then the first roll of round 6
        seat = index % 3
        decisions.append(roll(seat, 2))
        if index < 15:
            decisions.append(act(seat, type="end_turn"))
    hex_ = land(game, number=6)
    vertex = private_vertices(game, hex_)[0]
    game.board.buildings[vertex] = Building(1, SETTLEMENT)
    box = assert_exact(gs.analyze_position(game, decisions))
    snapshots = box["seats"][1]["rounds"]
    assert [s["round"] for s in snapshots] == [1, 2, 3, 4, 5]
    resource = TERRAIN_RESOURCE[hex_.terrain].name
    assert snapshots[0] == {"round": 1, "vp": 1, "public_vp": 1, "hand": {}, "settlements": 1, "cities": 0,
                            "routes": 0, "development_cards": 0,
                            "income": {name: round(value, 4) for name, value in sorted(
                                _income(game, vertex).items())}}
    assert snapshots[0]["income"][resource] >= round(5 / 36, 4)
    # 16 rolls = 6 rounds started: thirds are rounds 0-1, 2-3 and 4-5. Seat 0 rolled in every round.
    mix = box["seats"][0]["behavior"]["phase_mix"]
    assert {name: (mix[name]["rounds"], mix[name]["own_turns"], mix[name]["actions"]) for name in mix} == {
        "early": (2, 2, {"end_turn": 2, "roll": 2}), "mid": (2, 2, {"end_turn": 2, "roll": 2}),
        "late": (2, 2, {"end_turn": 1, "roll": 2})}
    assert mix["late"]["per_turn"] == {"end_turn": 0.5, "roll": 1.0}


def _income(game, vertex):
    from collections import Counter
    income = Counter()
    for hex_ in game.board.hexes.values():
        if vertex in hex_.vertices and hex_.terrain in TERRAIN_RESOURCE:
            income[TERRAIN_RESOURCE[hex_.terrain].name] += gs.pips(hex_.number) / 36
    return income


def test_dice_fairness_chi_square_against_two_dice():
    exact = {total: 6 - abs(7 - total) for total in range(2, 13)}  # 36 rolls in exact proportion
    assert gs.dice_fairness(exact) == {"rolls": 36, "chi_square": 0.0, "p_value": 1.0, "sevens": 6,
                                       "sevens_expected": 6.0}
    sevens = gs.dice_fairness({"7": 36})
    assert sevens["chi_square"] == 180.0 and sevens["p_value"] < 1e-6 and sevens["sevens"] == 36
    # The 5% critical value of chi-square with 10 degrees of freedom is 18.307.
    x = 18.307 / 2
    import math
    assert abs(math.exp(-x) * sum(x ** k / math.factorial(k) for k in range(5)) - 0.05) < 1e-4
    assert gs.dice_fairness({})["p_value"] is None
    chosen = assert_exact(gs.analyze_position(position(), [roll(0, 2), act(0, type="end_turn")]))
    assert chosen["game"]["dice"]["fairness"] | {"p_value": None} == {  # injected dice are choices, not 2d6
        "rolls": 0, "chi_square": None, "p_value": None, "sevens": 0, "sevens_expected": 0.0,
        "chosen_rolls_excluded": 1}
    box = assert_exact(gs.analyze(gs.record_from_replay(play("base", 3, seed=11, max_steps=500).replay_record())))
    fairness = box["game"]["dice"]["fairness"]
    assert fairness["rolls"] == box["game"]["rolls"] and 0 <= fairness["p_value"] <= 1


def test_web_redaction_sends_none_of_the_experiment_records():
    from catan_engine.seafarers_room_stats import public_box_score
    box = assert_exact(gs.analyze(gs.record_from_replay(play("base", 3, seed=11, max_steps=900).replay_record())))
    assert box["seats"][0]["trading"]["detail"] is not None and box["game"]["placements"]
    for viewer in (None, 0, 1):
        public = public_box_score(box, viewer)
        assert not {"board", "placements", "dice"} & set(public["game"])
        for seat in public["seats"]:
            assert not {"placements", "rounds", "behavior"} & set(seat)
            assert "detail" not in seat["trading"]
        text = json.dumps(public)
        assert "partner_was_leader" not in text and "phase_mix" not in text and "layout_hash" not in text


# ---------- regression tests from the Sol review ----------

def test_traded_with_leader_is_strict_and_ties_are_reported_apart():
    game = position(phase="action")  # empty board: everyone has 0 public VP, a three-way tie
    game.players[0].resources[Resource.BRICK] = 1
    game.players[1].resources[Resource.ORE] = 1
    box = assert_exact(gs.analyze_position(game, [act(0, type="propose_trade", to=1, give={"BRICK": 1},
                                                      receive={"ORE": 1}), act(1, type="accept_trade", id=1)]))
    detail = box["seats"][0]["trading"]["detail"]
    trade = detail["player_trades"][0]
    assert (trade["partner_was_leader"], trade["partner_tied_leader"]) == (False, True)
    assert (detail["player_trades_with_leader"], detail["player_trades_with_tied_leader"]) == (0, 1)


def test_a_truncated_gzip_replay_is_one_unsupported_record(tmp_path):
    data = gzip.compress(json.dumps({"x": 1}).encode())
    (tmp_path / "cut.json.gz").write_bytes(data[:len(data) // 2])
    row = {"seats": ["a", "b", "c"], "outcome": "completed", "error": None, "winner": 0, "steps": 1}
    (tmp_path / "games.jsonl").write_text(json.dumps({**row, "replay_file": "cut.json.gz"}) + "\n"
                                          + json.dumps({**row, "replay_file": "missing.json.gz"}) + "\n")
    records = gs.load_records(tmp_path)
    assert [r["status"] for r in records] == ["unsupported", "unsupported"]
    assert "EOFError" in records[0]["reason"]


def test_pre_roll_actions_belong_to_their_own_round_and_snapshots_precede_them():
    game = position()
    game.players[0].development.append("YEAR_OF_PLENTY")
    plenty = act(0, type="play_development", card="YEAR_OF_PLENTY", resources=["ORE", "ORE"])
    decisions = [plenty]  # before the very first roll of the game
    for index in range(4):  # round 1 (3 seats), then seat 0 opens round 2
        seat = index % 3
        decisions += [roll(seat, 2), act(seat, type="end_turn")]
    game.players[0].development.append("YEAR_OF_PLENTY")
    decisions.insert(7, act(0, type="play_development", card="YEAR_OF_PLENTY", resources=["GRAIN", "GRAIN"]))
    # decisions: YoP, r0 e, r1 e, r2 e, [round 1 complete] YoP, r0 e
    box = assert_exact(gs.analyze_position(game, decisions))
    snapshots = box["seats"][0]["rounds"]
    assert [s["round"] for s in snapshots] == [1]
    assert snapshots[0]["hand"] == {"ORE": 2}  # the second Year of Plenty came after the boundary
    mix = box["seats"][0]["behavior"]["phase_mix"]
    played = {name: block["actions"].get("play_development", 0) for name, block in mix.items()}
    assert sum(played.values()) == 2  # the pre-first-roll play is no longer dropped
    assert played["early"] == 1 and played["mid"] == 1  # rounds 0 and 1 of two: the first and second third
    # A record ending right after the turn that completes a round still has that round's snapshot.
    ended = assert_exact(gs.analyze_position(game, decisions[:7]))
    assert [s["round"] for s in ended["seats"][1]["rounds"]] == [1]
    final = box["seats"][0]["final_state"]
    assert final["hand"] == {"ORE": 2, "GRAIN": 2} and final["vp"] == 0 and final["round"] == 1  # complete rounds


# ---------- C&K value roll-ups: knight usage, Inventor, progress cards and improvements ----------

def _path_vertices(game, hex_, count):
    """``count`` consecutive vertices around ``hex_`` with the edges joining them (a road path)."""
    vertices = list(hex_.vertices)
    chain = [vertices[0]]
    while len(chain) < count:
        for edge in game.board.incident_edges(chain[-1]):
            other = edge.other(chain[-1])
            if other in hex_.vertices and other not in chain:
                chain.append(other)
                break
    edges = [next(e.id for e in game.board.incident_edges(a) if e.other(a) == b) for a, b in zip(chain, chain[1:])]
    return chain, edges


def _road(game, owner, *edge_ids):
    for edge_id in edge_ids:
        game.board.routes[edge_id] = Route(owner, RouteKind.ROAD)


def test_knight_moves_displacements_and_retreats_are_counted_for_both_sides():
    game = position(ck=True, phase="action")
    hex_ = land(game, number=5)
    (a, b, c, d, e), (ab, bc, cd, de) = _path_vertices(game, hex_, 5)
    _road(game, 0, ab)
    _road(game, 1, bc)
    _road(game, 0, de)
    game.board.knights.update({a: Knight(0, KnightLevel.STRONG, True), b: Knight(1, KnightLevel.BASIC, True),
                               d: Knight(0, KnightLevel.BASIC, True)})
    decisions = [act(0, type="move_knight", from_vertex=d, to_vertex=e),
                 act(0, type="displace_knight", from_vertex=a, to_vertex=b),
                 act(1, type="retreat_knight", vertex=c)]
    box = assert_exact(gs.analyze_position(game, decisions))
    mover, victim = box["seats"][0]["cards"]["knights"], box["seats"][1]["cards"]["knights"]
    assert mover["moved"] == 1 and mover["displaced_made"] == 1 and mover["displaced_suffered"] == 0
    assert victim["displaced_suffered"] == 1 and victim["retreats"] == 1 and victim["displaced_made"] == 0
    assert mover["chases"] == 0 and mover["deserter_lost"] == 0


def test_a_knight_chasing_the_robber_is_a_chase_not_a_move():
    game = position(ck=True, phase="action")
    game.barbarians_have_attacked = True
    robber = game.board.hexes[game.board.robber_hex] if game.board.robber_hex else None
    if robber is None or robber.terrain is Terrain.SEA:
        robber = land(game, number=5)
        game.board.robber_hex = robber.id
    vertex = robber.vertices[0]
    game.board.knights[vertex] = Knight(0, KnightLevel.BASIC, True)
    target = land(game, exclude=(robber.id,))
    box = assert_exact(gs.analyze_position(game, [act(0, type="chase_token", knight_vertex=vertex, token="robber",
                                                      hex=target.id)]))
    knights = box["seats"][0]["cards"]["knights"]
    assert knights["chases"] == 1 and knights["chases_by_token"] == {"robber": 1} and knights["moved"] == 0
    assert box["seats"][0]["transfers"]["robber_moves"] == 1


def test_deserter_counts_the_strength_removed_and_the_knight_gained():
    game = position(ck=True, phase="action")
    hex_ = land(game, number=5)
    (a, b, c), (ab, bc) = _path_vertices(game, hex_, 3)
    _road(game, 0, ab)
    game.board.knights[c] = Knight(1, KnightLevel.STRONG, False)
    game.players[0].progress_cards = ["DESERTER"]
    decisions = [{"player": 0, "action": {"type": "play_progress", "card": "DESERTER", "player": 1}},
                 act(1, type="progress_choice", vertex=c),
                 act(0, type="progress_choice", vertex=b, level="STRONG")]
    box = assert_exact(gs.analyze_position(game, decisions))
    actor, victim = box["seats"][0]["cards"], box["seats"][1]["cards"]
    assert actor["knights"]["deserter_gained"] == 1 and victim["knights"]["deserter_lost"] == 1
    assert actor["progress_value"]["DESERTER"]["played"] == 1
    assert actor["progress_value"]["DESERTER"]["strength_removed"] == 2
    assert victim["progress_value"]["DESERTER"] == {"played": 0, "cards_gained": 0, "cards_taken": 0,
                                                     "cards_saved": 0, "cards_lost": 0, "vp": 0, "benefit": 0,
                                                     "strength_lost": 2}
    assert "DESERTER" not in box["seats"][2]["cards"]["progress_value"]
    # The ranking metric is the player's realised benefit: a seat that was only hit by the card has none.
    assert gs.seat_metrics(box["seats"][0], box["game"])["progress_value_DESERTER"] == 0.0
    assert gs.seat_metrics(box["seats"][1], box["game"])["progress_value_DESERTER"] is None


def test_inventor_swaps_are_logged_with_the_pip_change_for_every_seat():
    game = position(ck=True, phase="action")
    mine, other = land(game, number=5), land(game, number=3)
    vertex = private_vertices(game, mine, numbers=(other.number,))[0]
    game.board.buildings[vertex] = Building(0, SETTLEMENT)
    rival = private_vertices(game, other, numbers=(mine.number,))[0]
    game.board.buildings[rival] = Building(1, CITY)
    game.players[0].progress_cards = ["INVENTOR"]
    order = list(game.board.hexes)  # the engine lists swaps in board order
    hex_a, hex_b = sorted([mine, other], key=lambda h: order.index(h.id))
    box = assert_exact(gs.analyze_position(game, [act(0, type="play_progress", card="INVENTOR",
                                                      hex_a=hex_a.id, hex_b=hex_b.id)]))
    assert box["game"]["inventor_swaps"] == [{"turn": 10, "player": 0, "hex_a": hex_a.id, "hex_b": hex_b.id,
                                              "numbers": [hex_a.number, hex_b.number], "pip_delta": [-2, 2, 0]}]
    value = box["seats"][0]["cards"]["progress_value"]["INVENTOR"]
    assert value["played"] == 1 and value["pip_delta"] == -2 and value["pip_delta_from_others"] == 0
    hit = box["seats"][1]["cards"]["progress_value"]["INVENTOR"]
    assert hit["played"] == 0 and hit["pip_delta"] == 0 and hit["pip_delta_from_others"] == 2
    assert "INVENTOR" not in box["seats"][2]["cards"]["progress_value"]


def test_merchant_fleet_value_is_its_trades_and_the_discount_they_saved():
    game = position(ck=True, phase="action")
    game.players[0].resources[Resource.ORE] = 4
    game.players[0].progress_cards = ["MERCHANT_FLEET"]
    decisions = [act(0, type="play_progress", card="MERCHANT_FLEET", material="ORE"),
                 act(0, type="maritime_trade", give="ORE", get="BRICK", count=2)]
    box = assert_exact(gs.analyze_position(game, decisions))
    seat = box["seats"][0]
    assert seat["trading"]["bank_by_rate"]["2:1 merchant_fleet"] == {"trades": 1, "given": 4, "received": 2,
                                                                     "discount_saved": 4}
    fleet = seat["cards"]["progress_value"]["MERCHANT_FLEET"]
    assert fleet["played"] == 1 and fleet["trades"] == 1 and fleet["discount_saved"] == 4
    assert fleet["cards_saved"] == 4 and fleet["benefit"] == 4 and fleet["cards_gained"] == 0


def test_medicine_and_crane_savings_use_the_engine_costs():
    game = position(ck=True, phase="action")
    hex_ = land(game, number=5)
    vertex = private_vertices(game, hex_)[0]
    game.board.buildings[vertex] = Building(0, SETTLEMENT)
    game.players[0].resources.update({Resource.ORE: 2, Resource.GRAIN: 1})
    game.players[0].commodities[Commodity.PAPER] = 1
    game.players[0].improvements["SCIENCE"] = 1
    game.players[0].progress_cards = ["MEDICINE", "CRANE"]
    decisions = [act(0, type="play_progress", card="MEDICINE", vertex=vertex),
                 act(0, type="play_progress", card="CRANE", track="SCIENCE")]
    box = assert_exact(gs.analyze_position(game, decisions))
    value = box["seats"][0]["cards"]["progress_value"]
    assert value["MEDICINE"]["cards_saved"] == 2 and value["MEDICINE"]["benefit"] == 2  # 5-card city for 3
    assert value["CRANE"]["cards_saved"] == 1  # level 2 costs 2 commodities, Crane takes 1
    science = box["seats"][0]["cards"]["improvement_value"]["SCIENCE"]
    assert science == {"level": 2, "commodities_spent": 1, "level_turns": {"2": 10}, "draws": 0,
                       "metropolis": False, "aqueduct_cards": 0}
    assert box["seats"][0]["cards"]["improvement_value"]["TRADE"]["level"] == 0


def test_aqueduct_cards_are_the_science_track_benefit():
    game = position("new-shores", 4, ck=True)
    gold = land(game, terrain=Terrain.GOLD)
    game.board.buildings[private_vertices(game, gold)[0]] = Building(0, SETTLEMENT)
    game.players[1].improvements["SCIENCE"] = 3
    decisions = [roll(0, gold.number, "TRADE"), act(0, type="choose_gold", resources=["ORE"]),
                 act(1, type="choose_aqueduct", resource="BRICK")]
    box = assert_exact(gs.analyze_position(game, decisions))
    science = box["seats"][1]["cards"]["improvement_value"]["SCIENCE"]
    assert science["level"] == 3 and science["aqueduct_cards"] == 1 and science["level_turns"] == {}
    assert gs.seat_metrics(box["seats"][1], box["game"])["aqueduct_cards"] == 1
    assert gs.seat_metrics(box["seats"][0], box["game"])["aqueduct_cards"] == 0
    assert box["seats"][1]["cards"]["improvement_value"]["TRADE"] == {
        "level": 0, "commodities_spent": 0, "level_turns": {}, "draws": 0, "metropolis": False,
        "trading_house_trades": 0, "trading_house_saved": 0}


def test_a_promotion_to_mighty_is_the_politics_track_benefit():
    game = position(ck=True, phase="action")
    hex_ = land(game, number=5)
    (a, b), (ab,) = _path_vertices(game, hex_, 2)
    _road(game, 0, ab)
    game.board.knights[a] = Knight(0, KnightLevel.STRONG, True)
    game.players[0].improvements["POLITICS"] = 3
    game.players[0].resources.update({Resource.WOOL: 1, Resource.ORE: 1})
    box = assert_exact(gs.analyze_position(game, [act(0, type="promote_knight", vertex=a)]))
    politics = box["seats"][0]["cards"]["improvement_value"]["POLITICS"]
    assert politics["level"] == 3 and politics["mighty_promotions"] == 1
    assert box["seats"][0]["cards"]["knights"]["promoted"] == 1


def test_ck_value_metrics_are_none_outside_cities_and_knights_and_when_never_played():
    base = assert_exact(gs.analyze_position(position(), [roll(0, 4)]))
    metrics = gs.seat_metrics(base["seats"][0], base["game"])
    assert metrics["knight_moves"] is None and metrics["progress_value_MERCHANT_FLEET"] is None
    assert metrics["improvement_science_level"] is None and metrics["inventor_swaps"] is None
    game = position(ck=True, phase="action")
    game.players[0].resources[Resource.ORE] = 4
    game.players[0].progress_cards = ["MERCHANT_FLEET"]
    ck = assert_exact(gs.analyze_position(game, [act(0, type="play_progress", card="MERCHANT_FLEET", material="ORE"),
                                                 act(0, type="maritime_trade", give="ORE", get="BRICK", count=2)]))
    metrics = gs.seat_metrics(ck["seats"][0], ck["game"])
    assert metrics["progress_value_MERCHANT_FLEET"] == 4.0 and metrics["progress_value_MEDICINE"] is None
    assert metrics["knight_moves"] == 0.0 and metrics["inventor_swaps"] == 0.0
    assert metrics["improvement_science_level"] == 0.0 and metrics["displacements_made"] == 0.0
    assert all(f"progress_value_{card}" in gs.METRICS for deck in gs._rules.PROGRESS_DECKS.values() for card in deck)


def test_diplomat_counts_a_relocation_only_when_the_free_route_is_built():
    def play(replace: bool):
        game = position(ck=True, phase="action")
        hex_ = land(game, number=5)
        (a, b, c, d), (ab, bc, cd) = _path_vertices(game, hex_, 4)
        _road(game, 0, ab, bc)
        game.players[0].progress_cards = ["DIPLOMAT"]
        follow = act(0, type="build_route", edge=cd, kind="ROAD") if replace else act(0, type="finish_road_building")
        box = assert_exact(gs.analyze_position(game, [act(0, type="play_progress", card="DIPLOMAT", edge=ab), follow]))
        seat = box["seats"][0]
        return seat["cards"]["progress_value"]["DIPLOMAT"], seat["building"]["counts"]

    value, counts = play(replace=True)
    assert value["own_routes_removed"] == 1 and value["own_relocations"] == 1 and counts.get("diplomat_road") == 1
    value, counts = play(replace=False)
    assert value["own_routes_removed"] == 1 and value["own_relocations"] == 0 and "diplomat_road" not in counts


def test_preventable_loss_counts_a_city_inactive_knights_would_have_saved():
    # Activation wins the attack outright, or lifts the seat above the weakest other exposed seat.
    assert gs.preventable_loss(0, [0, 0, 0], 1, 1, {0})
    assert gs.preventable_loss(0, [0, 1, 0], 2, 5, {0, 1})
    # Not enough: still tied with (or below) the weakest rival and the attack still lost.
    assert not gs.preventable_loss(0, [0, 1, 0], 1, 5, {0, 1})
    assert not gs.preventable_loss(0, [0, 0, 0], 0, 1, {0})


def test_a_city_lost_beside_an_inactive_knight_is_a_preventable_loss():
    game = position(ck=True)
    fields = land(game, terrain=Terrain.FIELDS)
    vertex, other = private_vertices(game, fields)[:2]
    game.board.buildings[vertex] = Building(0, CITY)
    free = [v for v in sorted(game.board.vertices) if v not in fields.vertices and v not in game.board.buildings]
    game.board.knights[free[10]] = Knight(0, KnightLevel.BASIC, False)
    game.players[0].commodities[Commodity.PAPER] = 2
    game.barbarian_distance = 1
    box = assert_exact(gs.analyze_position(game, [roll(0, fields.number, "BARBARIAN"),
                                                  act(0, type="choose_city_loss", vertex=vertex)]))
    seat = box["seats"][0]
    assert seat["cards"]["preventable_city_losses"] == 1
    assert seat["cards"]["inactive_knight_strength_at_attacks"] == 1
    attack = box["game"]["barbarian_attacks"][0]
    assert attack["losers"] == [0] and attack["inactive"][0] == 1 and attack["contributions"] == [0, 0, 0]
    metrics = gs.seat_metrics(seat, box["game"])
    assert metrics["preventable_city_losses"] == 1 and metrics["cities_lost"] == 1
    assert metrics["unspent_commodities"] >= 2 and metrics["discarded_commodities"] == 0
    base = assert_exact(gs.analyze_position(position(), [roll(0, 4)]))
    assert gs.seat_metrics(base["seats"][0], base["game"])["unspent_commodities"] is None
