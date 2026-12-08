"""Seeded random boards for 3-4 player New Shores and Four Islands, in the engine, rooms, saves and experiments."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

import pytest

from catan_engine import experiments as ex
from catan_engine import game_stats as gs
from catan_engine import headless
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.model import Terrain
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_maps import SEAFARERS_BOARD_SALT, board_algorithm, build_scenario
from catan_engine.seafarers_saves import pack_game
from catan_engine.seafarers_server import Room, RoomApplication
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot

MAPS = [("new-shores", 3), ("new-shores", 4), ("four-islands", 3), ("four-islands", 4)]


def _native_built() -> bool:
    try:
        from catan_engine import _catan_native  # noqa: F401
        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(not _native_built(), reason="native backend not built")


def land(game):
    return [(h.id, h.terrain, h.number) for h in sorted(game.board.hexes.values(), key=lambda h: h.id)
            if h.terrain is not Terrain.SEA]


def groups(game):
    """Hex id -> pool: New Shores keeps its main island and its outer islands apart; Four Islands is one pool."""
    island = game.scenario.island_by_vertex
    return {h.id: ("main" if island[h.vertices[0]] == "main" else "outer")
            if game.scenario.scenario_id == "new-shores" else "all"
            for h in game.board.hexes.values() if h.terrain is not Terrain.SEA}


def inventory(game):
    pools = groups(game)
    return {pool: (Counter(game.board.hexes[h].terrain for h in pools if pools[h] == pool),
                   Counter(game.board.hexes[h].number for h in pools if pools[h] == pool))
            for pool in set(pools.values())}


def red_tokens_touch(game):
    red = [h for h in game.board.hexes.values() if h.number in (6, 8)]
    return any(len(set(a.vertices) & set(b.vertices)) >= 2 for i, a in enumerate(red) for b in red[i + 1:])


@pytest.mark.parametrize("scenario,players", MAPS)
def test_board_seed_shuffles_land_within_groups_and_keeps_everything_else(scenario, players):
    shipped = SeafarersGame(scenario, players, seed=3)
    layouts = set()
    for board_seed in range(40):
        game = SeafarersGame(scenario, players, seed=3, board_seed=board_seed)
        assert game.board_seed == board_seed
        assert inventory(game) == inventory(shipped), board_seed  # terrain and numbers per group
        assert not red_tokens_touch(game), board_seed
        assert all((h.terrain is Terrain.DESERT) == (h.number is None) for h in game.board.hexes.values()
                   if h.terrain is not Terrain.SEA)
        # Sea, shapes, ids, harbors, islands and the pirate stay as printed.
        assert {h.id for h in game.board.hexes.values() if h.terrain is Terrain.SEA} == {
            h.id for h in shipped.board.hexes.values() if h.terrain is Terrain.SEA}
        assert game.board.edges == shipped.board.edges and game.board.vertices == shipped.board.vertices
        assert game.scenario.ports == shipped.scenario.ports
        assert game.scenario.island_by_vertex == shipped.scenario.island_by_vertex
        assert game.board.pirate_hex == shipped.board.pirate_hex
        # Robber: the scenario rule (desert, else the 12).
        robber = game.board.hexes[game.board.robber_hex]
        deserts = [h for h in game.board.hexes.values() if h.terrain is Terrain.DESERT]
        assert robber == (deserts[0] if deserts else next(h for h in game.board.hexes.values() if h.number == 12))
        assert all(game.layout["hexes"][h.id]["terrain"] == h.terrain.name.lower()
                   and game.layout["hexes"][h.id]["number"] == h.number for h in game.board.hexes.values())
        layouts.add(tuple(land(game)))
    assert len(layouts) == 40
    # The layout depends only on the board seed (and the map), never on the game seed.
    assert land(SeafarersGame(scenario, players, seed=99, board_seed=7)) == land(
        SeafarersGame(scenario, players, seed=3, board_seed=7))


@pytest.mark.parametrize("players", [3, 4])
def test_new_shores_keeps_gold_outside_and_the_desert_on_the_main_island(players):
    for board_seed in range(40):
        game = SeafarersGame("new-shores", players, seed=1, board_seed=board_seed)
        pools = groups(game)
        assert all(pools[h.id] == "outer" for h in game.board.hexes.values() if h.terrain is Terrain.GOLD)
        assert all(pools[h.id] == "main" for h in game.board.hexes.values() if h.terrain is Terrain.DESERT)
        assert sum(h.terrain is Terrain.DESERT for h in game.board.hexes.values()) == (players == 4)


def test_board_seeds_are_versioned_and_pinned():
    # A board seed must always mean one layout: pin one board per map (bump SEAFARERS_BOARD_SALT to change it).
    assert SEAFARERS_BOARD_SALT == "seafarers-island-groups-v1"
    digest = {key: gs.board_block(SeafarersGame(*key, seed=0, board_seed=2026))["layout_hash"][:12] for key in MAPS}
    assert len(set(digest.values())) == 4
    again = {key: gs.board_block(SeafarersGame(*key, seed=5, board_seed=2026))["layout_hash"][:12] for key in MAPS}
    assert digest == again


@pytest.mark.parametrize("scenario,players", MAPS)
def test_default_games_are_unchanged(scenario, players):
    game = SeafarersGame(scenario, players, seed=11)
    assert "board_seed" not in vars(game) and game.board_seed is None
    printed = build_scenario(scenario, players, 11)
    assert [(h.id, h.terrain, h.number) for h in game.board.hexes.values()] == [
        (h.id, h.terrain, h.number) for h in printed.board.hexes.values()]
    assert game.board.robber_hex == printed.board.robber_hex


def test_board_seed_with_random_desert_is_an_error():
    with pytest.raises(ValueError, match="random_desert"):
        SeafarersGame("new-shores", 4, seed=1, board_seed=1, random_desert=True)


# ---------- headless games, replays and game_stats ----------

@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_native)])
@pytest.mark.parametrize("scenario,players", MAPS)
def test_headless_random_board_games_complete_and_verify(scenario, players, backend):
    row = headless.play_game(21, ["catan_engine.expansion_builder:seafarers_marginal"] * players, scenario=scenario, players=players, board_seed=808,
                             backend=backend, keep_replay=True, target_score=6)
    assert row["outcome"] == "completed" and row["board_seed"] == 808
    assert row["stats"]["status"] == "ok", row["stats"]
    assert row["stats"]["game"]["board"]["board_seed"] == 808
    replay = row["replay"]
    assert replay["board_seed"] == 808 and replay["board_algorithm"] == board_algorithm(scenario)
    box = gs.analyze(gs.record_from_replay(replay))
    assert box["status"] == "ok" and box["game"]["board"]["layout_hash"] == row["stats"]["game"]["board"]["layout_hash"]
    # The board seed is part of the game: the same decisions on another board do not reproduce.
    assert gs.analyze(gs.record_from_replay({**replay, "board_seed": 809}))["status"] == "unreproducible"
    with pytest.raises(ValueError, match="board algorithm"):
        type(headless.make_env(scenario, players, backend=backend)).replay(
            {**replay, "board_algorithm": "terrain-and-numbers-v1"})


# ---------- web rooms and saves ----------

def started(app, scenario, players, **create):
    room, host = app.create({"scenario_id": scenario, "player_count": players, "seed": 4242, **create})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    return room, host


@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_native)])
@pytest.mark.parametrize("scenario,players,expansions", [
    ("new-shores", 3, []), ("four-islands", 4, []), ("new-shores", 4, ["cities_knights"])])
def test_rooms_start_on_a_random_board_that_survives_save_and_restore(tmp_path, scenario, players, expansions, backend):
    app = RoomApplication(save_dir=tmp_path, backend=backend)
    room, host = started(app, scenario, players, expansions=expansions)
    printed = SeafarersGame(scenario, players, seed=4242)
    expected = SeafarersGame(scenario, players, seed=4242, board_seed=4242,
                             cities_knights=bool(expansions))
    view = room.view(host)
    shown = {hid: (tile["terrain"], tile["number"]) for hid, tile in view["game"]["layout"]["hexes"].items()}
    assert shown == {hid: (tile["terrain"], tile["number"]) for hid, tile in expected.layout["hexes"].items()}
    assert shown != {hid: (tile["terrain"], tile["number"]) for hid, tile in printed.layout["hexes"].items()}
    assert view["options"]["random_board"] and not view["options"]["random_desert"]
    assert room.game.board_seed == 4242
    human = ExpansionBuilder(5)
    for _ in range(6):
        if room.game.acting_players == [0]:
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    before, code = deepcopy(room.game), room.code
    app.close()
    app = RoomApplication(save_dir=tmp_path, backend=backend)
    restored = app.get(code)
    assert pack_game(restored.game) == pack_game(before) and restored.game.board_seed == 4242
    for seat in range(players):
        assert restored.game.view(seat) == before.view(seat)
    restored.bot_control(host, {"command": "resume", "revision": restored.revision})
    for _ in range(6):
        if restored.game.acting_players == [0]:
            restored.act(host, human.choose_action(bot_observation(restored.game, 0)), restored.revision)
    assert restored.game.board_seed == 4242
    app.close()


def test_greater_catan_rooms_keep_their_own_board():
    # Every other map has a random board now; Greater Catan deals its own seeded tiles (no board_seed).
    for players in (3, 4):
        room = Room("FIXED", "greater-catan", players, "Host", seed=7)
        assert not room.random_board
    room = Room("GCROOM", "greater-catan", 3, "Host", seed=7)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    assert room.game.board_seed is None and "random_board" not in room.view(room.host_token)["options"]


@pytest.mark.parametrize("players,expansions", [(3, None), (4, None), (4, ["cities_knights"]), (5, None), (6, None)])
def test_base_rooms_start_on_a_random_board(players, expansions):
    room = Room("BASERB", "base", players, "Host", seed=11, expansions=expansions,
                options={"random_desert": True} if players <= 4 else None)
    assert room.random_board and room.options["random_desert"] is False
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    assert room.game.board_seed == 11 and not room.game.random_desert
    assert room.view(room.host_token)["options"]["random_board"] is True
    fixed = SeafarersGame("base", players, 11)
    terrain = lambda game: sorted(h.terrain.name for h in game.board.hexes.values())
    assert terrain(room.game) == terrain(fixed)
    assert any((room.game.board.hexes[h].terrain, room.game.board.hexes[h].number)
               != (fixed.board.hexes[h].terrain, fixed.board.hexes[h].number) for h in fixed.board.hexes)


def test_random_board_supersedes_a_saved_random_desert_option():
    room = Room("OLDSAV", "new-shores", 4, "Host", seed=7, options={"random_desert": True})
    assert room.options["random_desert"] is False
    room.options["random_desert"] = True  # a lobby saved before random boards restores this verbatim
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    assert not room.game.random_desert and room.game.board_seed == 7


def test_scenario_catalog_hides_the_random_desert_where_the_board_is_random():
    from http.server import ThreadingHTTPServer
    import threading
    from urllib.request import urlopen
    from catan_engine.seafarers_server import make_handler
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(RoomApplication()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/scenarios", timeout=30) as response:
            catalog = {item["id"]: item for item in json.loads(response.read())["scenarios"]}
    finally:
        server.shutdown()
        server.server_close()
    assert catalog["base"]["random_desert_players"] == [] and catalog["base"]["random_board_players"] == [3, 4, 5, 6]
    assert catalog["new-shores"]["random_desert_players"] == []
    for scenario in ("new-shores", "four-islands", "through-the-desert", "fog-islands"):
        assert catalog[scenario]["random_board_players"] == [3, 4, 5, 6], scenario
    assert catalog["oceania"]["random_board_players"] == [3, 4]


def test_test_case_export_and_import_keep_the_random_board():
    room = Room("SNAPSH", "four-islands", 3, "Host", seed=31)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    document = json.loads(json.dumps(export_snapshot(room.game)))
    loaded = import_snapshot(document)
    assert loaded.board_seed == 31 and land(loaded) == land(room.game)
    assert export_snapshot(loaded) == document
    tampered = deepcopy(document)
    state = tampered["state"]
    seed_entry = next(pair for pair in state["items"] if pair[0] == "board_seed")
    seed_entry[1] = 32
    with pytest.raises(ValueError, match="terrain or number"):
        import_snapshot(tampered)


# ---------- experiments ----------

@pytest.mark.parametrize("scenario,players", MAPS)
def test_experiments_accept_random_boards_on_these_maps(scenario, players):
    spec = {"name": "random-seafarers", "question": "Do layouts vary?", "primary_metric": "win_rate",
            "rules": {"scenario": scenario, "players": players},
            "boards": {"mode": "random", "count": 2, "seed": 9}, "lineup": ["random"] * players}
    assert ex.validate(spec) == []
    resolved = ex.resolve(spec)
    assert resolved["boards"]["algorithm"] == board_algorithm(scenario)
    tasks = ex.expand(resolved)
    assert len({t["board_seed"] for t in tasks}) == 2 and all(t["board_seed"] is not None for t in tasks)
    greater = {**spec, "rules": {"scenario": "greater-catan", "players": 3}, "lineup": ["random"] * 3}
    assert any("not greater-catan" in error for error in ex.validate(greater))
