"""Initial placement rung 1: exploring setup wrapper and per-seat setup features."""
import math

import pytest

from catan_engine import initial_placement as ip
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.headless import make_env
from catan_engine.model import BuildingKind, Terrain

TERRAIN_NAME = {Terrain.HILLS: "brick", Terrain.FOREST: "lumber", Terrain.PASTURE: "wool",
                Terrain.FIELDS: "grain", Terrain.MOUNTAINS: "ore"}


class Recorder:
    """Stub post-setup policy: records what it was asked, answers with the first template."""

    def __init__(self):
        self.calls = []

    def choose_action(self, observation):
        self.calls.append(observation["view"]["phase"])
        return dict(observation["action_templates"][0])

    def cost(self):
        return {"calls": len(self.calls)}


def _setup(env, observation, agents):
    while observation["view"]["phase"] in ip.SETUP_TYPES:
        seat = env.actor
        observation = env.step(seat, agents[seat].choose_action(observation))["observation"]
    return observation


def test_wrapper_samples_setup_and_delegates_everything_else():
    env = make_env("base", 4, board_seed=11)
    observation = env.reset(seed=11)
    stubs = [Recorder() for _ in range(4)]
    agents = [ip.ExploringSetup(stub, 100 + seat) for seat, stub in enumerate(stubs)]
    observation = _setup(env, observation, agents)
    assert all(not stub.calls for stub in stubs)  # setup never reaches the wrapped policy
    assert [len(a.log) for a in agents] == [4, 4, 4, 4]
    assert [entry["type"] for entry in agents[0].log] == ["setup_settlement", "setup_route"] * 2
    seat = env.actor
    action = agents[seat].choose_action(observation)
    assert stubs[seat].calls == [observation["view"]["phase"]]
    assert action == observation["action_templates"][0]
    assert agents[seat].cost() == {"calls": 1}  # wrapped-policy introspection passes through


def test_distribution_sums_to_one_and_logged_propensity_matches_recomputation():
    env = make_env("new-shores", 4)
    observation = env.reset(seed=4)
    agents = [ip.ExploringSetup(Recorder(), 7 + seat) for seat in range(4)]
    while observation["view"]["phase"] in ip.SETUP_TYPES:
        seat = env.actor
        distribution = ip.setup_distribution(observation)
        assert math.isclose(sum(p for _, _, p in distribution), 1.0)
        assert len(distribution) == len(observation["action_templates"])
        action = agents[seat].choose_action(observation)
        record = ip.choice_record(observation, action)
        assert record["propensity"] == agents[seat].log[-1]["propensity"] > 0
        assert record["candidates"] == agents[seat].log[-1]["candidates"]
        observation = env.step(seat, action)["observation"]


def test_temperature_controls_variety():
    env = make_env("base", 4, board_seed=3)
    observation = env.reset(seed=3)
    cold = max(p for _, _, p in ip.setup_distribution(observation, settle_temperature=0.05))
    warm = max(p for _, _, p in ip.setup_distribution(observation, settle_temperature=5.0))
    assert cold > 0.3 > 0.1 > warm  # three vertices tie for the best first pick on this board


def test_factory_refuses_another_mode():
    env = make_env("base", 4, board_seed=1)
    observation = env.reset(seed=1)
    with pytest.raises(ValueError, match="'ck' games is playing a 'base' game"):
        ip.explore_ck_builder(1).choose_action(observation)


def _expected_pips(game, vertices):
    pips = dict.fromkeys(("brick", "lumber", "wool", "grain", "ore", "gold"), 0)
    for vertex in vertices:
        for hex_ in game.board.hexes.values():
            if vertex in hex_.vertices and hex_.number and hex_.number != 7:
                name = "gold" if hex_.terrain is Terrain.GOLD else TERRAIN_NAME.get(hex_.terrain)
                if name:
                    pips[name] += 6 - abs(7 - hex_.number)
    return pips


def test_ck_second_piece_is_a_city_and_its_pips_are_recorded_by_terrain():
    env = make_env("base", 4, cities_knights=True, board_seed=21)
    observation = env.reset(seed=21)
    agents = [ip.ExploringSetup(Recorder(), seat) for seat in range(4)]
    _setup(env, observation, agents)
    game = env.game
    for seat, agent in enumerate(agents):
        vertices = [e["action"]["vertex"] for e in agent.log if e["type"] == "setup_settlement"]
        routes = [(e["action"]["edge"], e["action"]["kind"]) for e in agent.log if e["type"] == "setup_route"]
        assert game.board.buildings[vertices[0]].kind is BuildingKind.SETTLEMENT
        assert game.board.buildings[vertices[1]].kind is BuildingKind.CITY
        row = ip.setup_features(env.observe(seat)["view"], seat, vertices, routes)
        assert row["second_is_city"] == 1
        city = {name: 0 for name in ip.CITY_TERRAINS}
        for hex_ in game.board.hexes.values():
            if vertices[1] in hex_.vertices and hex_.number and hex_.number != 7 and hex_.terrain.name.lower() in city:
                city[hex_.terrain.name.lower()] += 6 - abs(7 - hex_.number)
        assert {t: row[f"city_pips_{t}"] for t in ip.CITY_TERRAINS} == city
        expected = _expected_pips(game, vertices)
        assert {k: row[f"pips_{k}"] for k in expected} == expected  # the city counts once for resources
        assert row["total_pips"] == sum(expected.values()) == row["settle1_pips"] + row["settle2_pips"]


def test_features_on_a_fixed_base_board():
    env = make_env("base", 4, board_seed=5)
    observation = env.reset(seed=5)
    game = env.game
    port = next(p for p in game.scenario.ports if p.ratio == 3)
    vertex = port.vertices[0]
    observation = env.step(0, {"type": "setup_settlement", "vertex": vertex})["observation"]
    route = observation["action_templates"][0]
    env.step(0, route)
    row = ip.setup_features(env.observe(0)["view"], 0, [vertex], [(route["edge"], route["kind"])])
    expected = _expected_pips(game, [vertex])
    assert {k: row[f"pips_{k}"] for k in expected} == expected
    assert row["port_3to1"] == 1 and row["port_2to1_any"] == 0
    assert row["distinct_resources"] == sum(expected[r] > 0 for r in ip.RESOURCES)
    assert row["second_is_city"] == 0 and all(row[f"city_pips_{t}"] == 0 for t in ip.CITY_TERRAINS)
    assert row["sea_access"] == row["setup_ships"] == row["island_distance"] == row["island_reachable"] == 0
    numbers = [h.number for h in game.board.hexes.values() if vertex in h.vertices and h.number]
    assert row["duplicate_numbers"] == len(numbers) - len(set(numbers))


def test_game_rows_recompute_the_live_propensities_and_outcomes():
    env = make_env("base", 4, cities_knights=True, board_seed=8)
    observation = env.reset(seed=8)
    agents = [ip.ExploringSetup(ExpansionBuilder(seed), 50 + seat) for seat, seed in enumerate(range(4))]
    while env.actor is not None:
        seat = env.actor
        observation = env.step(seat, agents[seat].choose_action(observation))["observation"]
    game = env.game
    row = {"outcome": "completed", "winner": game.winner, "turns": game.turn, "seats": ["p"] * 4,
           "true_scores": [game._score(i, reveal_vp=True) for i in range(4)], "task_id": "t"}
    rows = ip.game_rows(env.replay_record(), row)
    assert [r["won"] for r in rows].count(1) == 1
    for seat, item in enumerate(rows):
        live = agents[seat].log
        settle = [e["propensity"] for e in live if e["type"] == "setup_settlement"]
        routes = [e["propensity"] for e in live if e["type"] == "setup_route"]
        assert [item["prop_settle1"], item["prop_settle2"]] == settle
        assert [item["prop_route1"], item["prop_route2"]] == routes
        assert math.isclose(item["log_propensity"], sum(math.log(p) for p in settle + routes))
        assert item["mode"] == "ck" and item["second_is_city"] == 1
        assert item["final_vp"] == row["true_scores"][seat]
        assert item["vp_round19"] is not None
        assert item["cities_pillaged"] == sum(d["player"] == seat and d["action"]["type"] == "choose_city_loss"
                                              for d in env.replay_record()["decisions"])
