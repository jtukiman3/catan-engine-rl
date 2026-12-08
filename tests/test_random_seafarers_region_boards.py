"""Seeded random boards for the Seafarers maps added after New Shores / Four Islands at 3-4 players:
Through the Desert, Fog Islands, Oceania, and every 5-6 player map (region-pool shuffles)."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

import pytest

from catan_engine import experiments as ex
from catan_engine import game_stats as gs
from catan_engine import headless
from catan_engine.model import Terrain
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_maps import (LEGACY_RANDOM_SEAFARERS_BOARDS, REGION_POOL_BOARDS, SEAFARERS_BOARD_SALT,
                                         board_algorithm,
                                         build_scenario, randomize_board, region_pools, supports_random_board)
from catan_engine.seafarers_saves import pack_game
from catan_engine.seafarers_server import Room, RoomApplication
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot

MAPS = sorted(REGION_POOL_BOARDS)
SEEDS = range(500)


def _native_built() -> bool:
    try:
        from catan_engine import _catan_native  # noqa: F401
        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(not _native_built(), reason="native backend not built")


def land(board):
    return [(h.id, h.terrain, h.number) for h in sorted(board.hexes.values(), key=lambda h: h.id)
            if h.terrain is not Terrain.SEA]


def inventory(board, pools):
    return {name: (Counter(board.hexes[h.id].terrain for h in tiles), Counter(board.hexes[h.id].number for h in tiles))
            for name, tiles in pools.items()}


def red_tokens_touch(board):
    red = [h for h in board.hexes.values() if h.number in (6, 8) and h.terrain is not Terrain.SEA]
    return any(len(set(a.vertices) & set(b.vertices)) >= 2 for i, a in enumerate(red) for b in red[i + 1:])


def test_every_map_but_greater_catan_has_a_random_board():
    assert REGION_POOL_BOARDS.isdisjoint(LEGACY_RANDOM_SEAFARERS_BOARDS)
    for scenario, counts in (("new-shores", (3, 4, 5, 6)), ("four-islands", (3, 4, 5, 6)), ("oceania", (3, 4)),
                             ("through-the-desert", (3, 4, 5, 6)), ("fog-islands", (3, 4, 5, 6))):
        assert all(supports_random_board(scenario, n) for n in counts), scenario
    assert not supports_random_board("greater-catan", 3) and not supports_random_board("greater-catan", 4)


def test_pools_follow_the_printed_regions():
    def names(scenario, players):
        return sorted(region_pools(build_scenario(scenario, players, 0)))
    assert names("through-the-desert", 3) == ["foreign-center", "foreign-east", "foreign-strip", "foreign-west", "main"]
    assert names("through-the-desert", 4) == ["foreign-southeast", "foreign-southwest", "foreign-strip",
                                              "foreign-west", "main"]
    assert names("through-the-desert", 5) == ["foreign-east", "foreign-west", "main", "small-east", "small-south",
                                              "small-southeast", "small-southwest"]
    assert names("fog-islands", 3) == names("fog-islands", 4) == ["lower", "upper"]
    assert names("fog-islands", 6) == ["east", "west"]
    assert names("oceania", 3) == names("oceania", 4) == ["east", "west"]
    assert names("new-shores", 5) == ["main", "outer"]
    assert names("four-islands", 6) == ["all"]
    for scenario, players in MAPS:
        scenario_ = build_scenario(scenario, players, 0)
        pools = region_pools(scenario_)
        pooled = [h.id for tiles in pools.values() for h in tiles]
        assert len(pooled) == len(set(pooled))
        # Every face-up land hex is in a pool, except the Through the Desert deserts (printed).
        assert set(pooled) == {h.id for h in scenario_.board.hexes.values() if h.terrain is not Terrain.SEA and not (
            scenario == "through-the-desert" and h.terrain is Terrain.DESERT)}


@pytest.mark.parametrize("scenario,players", MAPS)
def test_board_seed_shuffles_each_region_pool_and_keeps_everything_else(scenario, players):
    printed = build_scenario(scenario, players, 3)
    pools = region_pools(printed)
    expected = inventory(printed.board, pools)
    gold_pools = {name for name, tiles in pools.items() if any(h.terrain is Terrain.GOLD for h in tiles)}
    printed_deserts = {h.id for h in printed.board.hexes.values() if h.terrain is Terrain.DESERT}
    layouts = set()
    for board_seed in SEEDS:
        scenario_ = build_scenario(scenario, players, 3)
        randomize_board(scenario_, board_seed)
        board = scenario_.board
        assert inventory(board, pools) == expected, board_seed  # terrain and number multisets per region
        assert not red_tokens_touch(board), board_seed
        assert all((h.terrain is Terrain.DESERT) == (h.number is None) for h in board.hexes.values()
                   if h.terrain is not Terrain.SEA)
        assert {name for name, tiles in pools.items()
                if any(board.hexes[h.id].terrain is Terrain.GOLD for h in tiles)} == gold_pools
        if scenario == "through-the-desert":
            assert {h.id for h in board.hexes.values() if h.terrain is Terrain.DESERT} == printed_deserts
        # Sea, shapes, ids, harbors, islands, fog and the pirate stay as printed.
        assert {h.id for h in board.hexes.values() if h.terrain is Terrain.SEA} == {
            h.id for h in printed.board.hexes.values() if h.terrain is Terrain.SEA}
        assert board.edges == printed.board.edges and board.vertices == printed.board.vertices
        assert scenario_.ports == printed.ports and scenario_.layout["ports"] == printed.layout["ports"]
        assert scenario_.island_by_vertex == printed.island_by_vertex
        assert scenario_.start_islands == printed.start_islands
        assert scenario_.fog_truth == printed.fog_truth
        assert {h for h, t in scenario_.layout["hexes"].items() if t.get("fog")} == {
            h for h, t in printed.layout["hexes"].items() if t.get("fog")}
        assert board.pirate_hex == printed.board.pirate_hex
        # Robber: the scenario rule (desert, else the 12).
        deserts = [h for h in board.hexes.values() if h.terrain is Terrain.DESERT]
        assert board.hexes[board.robber_hex] == (deserts[0] if deserts else next(
            h for h in board.hexes.values() if h.number == 12 and h.terrain is not Terrain.SEA))
        assert all(scenario_.layout["hexes"][h.id]["terrain"] == h.terrain.name.lower()
                   and scenario_.layout["hexes"][h.id]["number"] == h.number
                   for h in board.hexes.values() if not scenario_.layout["hexes"][h.id].get("fog"))
        layouts.add(tuple(land(board)))
    assert len(layouts) > 450


@pytest.mark.parametrize("scenario,players", MAPS)
def test_layout_depends_only_on_the_board_seed(scenario, players):
    a = SeafarersGame(scenario, players, seed=3, board_seed=7)
    b = SeafarersGame(scenario, players, seed=99, board_seed=7)
    assert land(a.board) == land(b.board) and a.board.robber_hex == b.board.robber_hex
    assert a.board_seed == 7 and land(a.board) != land(SeafarersGame(scenario, players, seed=3, board_seed=8).board)


def test_board_seeds_are_pinned():
    # A board seed must always mean one layout (bump SEAFARERS_BOARD_SALT to change any of these).
    assert SEAFARERS_BOARD_SALT == "seafarers-island-groups-v1"
    digest = {key: gs.board_block(SeafarersGame(*key, seed=0, board_seed=2026))["layout_hash"][:12]
              for key in [("through-the-desert", 3), ("fog-islands", 4), ("oceania", 3), ("new-shores", 5),
                          ("four-islands", 6), ("through-the-desert", 6)]}
    assert digest == PINNED_RANDOM, digest
    # The original four kept their layouts (values computed before the region-pool maps were added).
    legacy = {key: gs.board_block(SeafarersGame(*key, seed=7, board_seed=2026))["layout_hash"][:12]
              for key in sorted(LEGACY_RANDOM_SEAFARERS_BOARDS)}
    assert legacy == {("four-islands", 3): "80fa24943c30", ("four-islands", 4): "7237b2a6b368",
                      ("new-shores", 3): "a18df3302a0b", ("new-shores", 4): "7841e781315f"}
    # 2026-12-08: NS 3p seed 2026 had a red token on gold; re-pinned under "+no-red-gold".


PINNED_RANDOM = {("through-the-desert", 3): "4dd803faa4e6", ("fog-islands", 4): "3a643de959b7",
                 ("oceania", 3): "4be66b1cc818", ("new-shores", 5): "c3a8edb06deb",
                 ("four-islands", 6): "03ae58bd2e43", ("through-the-desert", 6): "1da4e24c736a"}
# 2026-12-08: NS 5p and TD 6p re-pinned (no 6/8 on gold; board_algorithm gained "+no-red-gold" for these maps).


# Printed layouts (no board seed), computed before random boards reached these maps: unchanged bit for bit.
PRINTED = {("through-the-desert", 3): "f5cb0acda78f", ("through-the-desert", 4): "d99c9e6e355f",
           ("through-the-desert", 5): "4eb75335cdaa", ("through-the-desert", 6): "4eb75335cdaa",
           ("fog-islands", 3): "5b1a724c52fd", ("fog-islands", 4): "7a0e821a8396",
           ("fog-islands", 5): "141e6024f946", ("fog-islands", 6): "141e6024f946",
           ("oceania", 3): "af9ac7937352", ("oceania", 4): "674e8bda4725",
           ("new-shores", 5): "3ee66f5c9bd5", ("new-shores", 6): "3ee66f5c9bd5",
           ("four-islands", 5): "50a7c423453a", ("four-islands", 6): "50a7c423453a"}


@pytest.mark.parametrize("scenario,players", MAPS)
def test_printed_layout_is_unchanged_without_a_board_seed(scenario, players):
    game = SeafarersGame(scenario, players, seed=7)
    assert "board_seed" not in vars(game) and game.board_seed is None
    assert gs.board_block(game)["layout_hash"][:12] == PRINTED[(scenario, players)]
    printed = build_scenario(scenario, players, 7)
    assert land(game.board) == land(printed.board) and game.board.robber_hex == printed.board.robber_hex
    assert game.fog_truth == printed.fog_truth


# ---------- every map x player count plays, replays and restores ----------

@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_native)])
@pytest.mark.parametrize("scenario,players", MAPS)
def test_headless_random_board_games_complete_and_verify(scenario, players, backend):
    row = headless.play_game(21, ["catan_engine.expansion_builder:seafarers_marginal"] * players, scenario=scenario,
                             players=players, board_seed=808, backend=backend, keep_replay=True, target_score=5)
    assert row["outcome"] == "completed" and row["board_seed"] == 808
    assert row["stats"]["status"] == "ok", row["stats"]
    replay = row["replay"]
    assert replay["board_seed"] == 808 and replay["board_algorithm"] == board_algorithm(scenario)
    box = gs.analyze(gs.record_from_replay(replay))
    assert box["status"] == "ok" and box["game"]["board"]["layout_hash"] == row["stats"]["game"]["board"]["layout_hash"]
    assert gs.analyze(gs.record_from_replay({**replay, "board_seed": 809}))["status"] == "unreproducible"


@pytest.mark.parametrize("scenario,players", MAPS)
def test_snapshots_restore_random_and_printed_boards(scenario, players):
    for board_seed in (None, 31):
        game = SeafarersGame(scenario, players, seed=5, **({} if board_seed is None else {"board_seed": board_seed}))
        document = json.loads(json.dumps(export_snapshot(game)))
        loaded = import_snapshot(document)
        assert loaded.board_seed == board_seed and land(loaded.board) == land(game.board)
        assert loaded.fog_truth == game.fog_truth and export_snapshot(loaded) == document
    tampered = deepcopy(document)
    next(pair for pair in tampered["state"]["items"] if pair[0] == "board_seed")[1] = 32
    with pytest.raises(ValueError):
        import_snapshot(tampered)


def started(app, scenario, players, **create):
    room, host = app.create({"scenario_id": scenario, "player_count": players, "seed": 4242, **create})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    return room, host


@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_native)])
@pytest.mark.parametrize("scenario,players,expansions", [
    ("through-the-desert", 3, []), ("fog-islands", 4, []), ("oceania", 3, []), ("new-shores", 5, []),
    ("four-islands", 6, []), ("through-the-desert", 4, ["cities_knights"])])
def test_rooms_start_on_a_random_board_that_survives_save_and_restore(tmp_path, scenario, players, expansions, backend):
    app = RoomApplication(save_dir=tmp_path, backend=backend)
    room, host = started(app, scenario, players, expansions=expansions)
    expected = SeafarersGame(scenario, players, seed=4242, board_seed=4242, cities_knights=bool(expansions))
    printed = SeafarersGame(scenario, players, seed=4242)
    view = room.view(host)
    shown = {hid: (tile["terrain"], tile["number"]) for hid, tile in view["game"]["layout"]["hexes"].items()}
    assert shown == {hid: (tile["terrain"], tile["number"]) for hid, tile in expected.layout["hexes"].items()}
    assert shown != {hid: (tile["terrain"], tile["number"]) for hid, tile in printed.layout["hexes"].items()}
    assert view["options"]["random_board"] and room.game.board_seed == 4242
    before, code = deepcopy(room.game), room.code
    app.close()
    app = RoomApplication(save_dir=tmp_path, backend=backend)
    restored = app.get(code)
    assert pack_game(restored.game) == pack_game(before) and restored.game.board_seed == 4242
    for seat in range(players):
        assert restored.game.view(seat) == before.view(seat)
    app.close()


@pytest.mark.parametrize("scenario,players", [("through-the-desert", 5), ("oceania", 4)])
def test_experiments_accept_random_boards_on_these_maps(scenario, players):
    spec = {"name": "random-seafarers", "question": "Do layouts vary?", "primary_metric": "win_rate",
            "rules": {"scenario": scenario, "players": players},
            "boards": {"mode": "random", "count": 2, "seed": 9}, "lineup": ["random"] * players}
    assert ex.validate(spec) == []
    resolved = ex.resolve(spec)
    assert resolved["boards"]["algorithm"] == board_algorithm(scenario)
    tasks = ex.expand(resolved)
    assert len({t["board_seed"] for t in tasks}) == 2 and all(t["board_seed"] is not None for t in tasks)
    # Without boards.mode the map keeps its printed board, as before.
    printed = ex.expand(ex.resolve({**spec, "boards": {"count": 1, "seed": 9}}))
    assert all(t["board_seed"] is None for t in printed)
