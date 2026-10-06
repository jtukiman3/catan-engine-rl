"""Experiment framework: seeded random boards, spec validation, resumable runs and the standard report."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from catan_engine import game_stats as gs
from catan_engine import headless
from catan_engine.model import Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import SeafarersGame

ROOT = Path(__file__).resolve().parents[1]


def _native_built() -> bool:
    try:
        from catan_engine import _catan_native  # noqa: F401
        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(not _native_built(), reason="native backend not built")


def play(env, seed, *, players):
    observation = env.reset(seed=seed)
    agents = [RandomPolicy(seed * 1009 + seat, favor_building=True) for seat in range(players)]
    while env.actor is not None:
        observation = env.step(env.actor, agents[env.actor].choose_action(observation))["observation"]
    return env


def tiles(game):
    return [(h.id, h.terrain, h.number) for h in sorted(game.board.hexes.values(), key=lambda h: h.id)]


# ---------- the board as a game option ----------

# Captured from the engine before board_seed existed (commit 94e109c): weighted
# policies, seed 11, 400-decision cap. (scenario, players, C&K, backend) ->
# (state fingerprint, sha256 of the sorted replay record JSON).
GOLDEN = {
    ("base", 3, False, "python"): ("3af14e434121ff5842d9b86cd2a1455bc0d857147ca9e65a884d0fe728dcc30e",
                                   "adcb49e4c6c03f6efccd5e491ef2155c2fbe3121a14ed074a720d03092f599a1"),
    ("base", 4, False, "python"): ("bf0a866228c30fb1a9e5a1e80ea5001b8e991f9ae41fa2fd26062aacdc14aa96",
                                   "06ad2addcd5d7a8f6fa6b562b422d613b330ef495538f93c080ad9ddc006cd39"),
    ("new-shores", 4, False, "python"): ("9c192d4118c1933faec5d8293f74a4d7acb65a1a70e891b58fb9f7ba49c6fe08",
                                         "d77e4c0da8f93db3b334b8f1fc2164c2417113f2eb031a197b2bbcb4a12025e9"),
    ("base", 3, True, "python"): ("2356af7d87f6b0723b3d418e7e992a249513556c6106e503f2b5fb0ebada0816",
                                  "f34241c6dec4ef9130bac88687aa1920dd33e3e54d466f92505d8ab36bbfd168"),
    ("base", 5, False, "python"): ("75894019641809402c30594d5603540f78e7900b99c529749bbac6d527e1089b",
                                   "e984aef05f3c4463e53ddbeb9d1b5f62cf3ce55be1f34d5a7f3a861cc2b914cb"),
    ("base", 3, False, "rust"): ("d6de854dabfb6b66c999b4fc73c39de52595a60067d9d183c229105f2ab5d6c6",
                                 "36b1bd21941beb663252a9481726c406c47939ac9ff74e9f796a7c0eb2f55cf8"),
}


@pytest.mark.parametrize("case", GOLDEN, ids=lambda case: "-".join(map(str, case)))
def test_games_without_a_board_seed_are_byte_identical_to_before(case):
    scenario, players, ck, backend = case
    if backend == "rust" and not _native_built():
        pytest.skip("native backend not built")
    env = play(headless.make_env(scenario, players, cities_knights=ck, backend=backend, max_steps=400), 11,
               players=players)
    record = env.replay_record()
    assert "board_seed" not in record
    if backend == "python":
        assert "board_seed" not in vars(env.game)  # not even as None: it would change the fingerprint
    assert (env.fingerprint(), hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()) == GOLDEN[case]


def test_headless_rows_and_game_keys_without_a_board_seed_are_unchanged():
    row = headless.play_game(5, ["weighted", "random", "random"], keep_replay=True, max_steps=600)
    stats = row.pop("stats")
    for key in ("seconds", "stats_seconds"):
        row.pop(key)
    assert "board_seed" not in row and "timing" not in row
    assert hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest() == (
        "b797ed1956e714db82ec7d3cb3d6c9ef868742e63ea3a872776e092f0ec1f6b7")
    assert stats["status"] == "ok" and stats["game"]["game_key"] == "464afbed8ca2c48a"


def _red_tokens_touch(game) -> bool:
    red = [h for h in game.board.hexes.values() if h.number in (6, 8)]
    return any(len(set(a.vertices) & set(b.vertices)) >= 2 for i, a in enumerate(red) for b in red[i + 1:])


@pytest.mark.parametrize("players", [3, 4, 5, 6])
def test_random_boards_shuffle_the_scenario_tiles_and_never_touch_red_tokens(players):
    shipped = SeafarersGame("base", players, seed=3)
    layouts = set()
    for board_seed in range(40):
        game = SeafarersGame("base", players, seed=3, board_seed=board_seed)
        assert not _red_tokens_touch(game), board_seed
        assert sorted(map(str, (t for _, t, _ in tiles(game)))) == sorted(map(str, (t for _, t, _ in tiles(shipped))))
        assert sorted(n or 0 for *_, n in tiles(game)) == sorted(n or 0 for *_, n in tiles(shipped))
        assert game.board.hexes[game.board.robber_hex].terrain is Terrain.DESERT
        assert game.scenario.ports == shipped.scenario.ports  # ports keep the scenario's own seeded placement
        assert all(game.layout["hexes"][h.id]["terrain"] == h.terrain.name.lower()
                   and game.layout["hexes"][h.id]["number"] == h.number for h in game.board.hexes.values())
        layouts.add(tuple(tiles(game)))
    assert len(layouts) == 40
    # The layout depends only on the board seed, never on the game seed.
    assert tiles(SeafarersGame("base", players, seed=99, board_seed=7)) == tiles(
        SeafarersGame("base", players, seed=3, board_seed=7))


def test_random_boards_match_the_research_randomize_board():
    spec = importlib.util.spec_from_file_location("experiment_trader", ROOT / "scripts" / "experiment_trader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for players in (3, 4):
        for board_seed in (0, 5, 2026100500):
            research = SeafarersGame("base", players, seed=board_seed)
            module.randomize_board(research, board_seed)
            game = SeafarersGame("base", players, seed=board_seed, board_seed=board_seed)
            assert tiles(game) == tiles(research)
            assert game.board.robber_hex == research.board.robber_hex
            assert game.layout["hexes"] == research.layout["hexes"]


def test_board_seed_validation():
    with pytest.raises(ValueError, match="only available for the base scenario"):
        SeafarersGame("new-shores", 3, seed=1, board_seed=1)
    with pytest.raises(ValueError, match="integer"):
        SeafarersGame("base", 3, seed=1, board_seed=True)
    with pytest.raises(ValueError, match="random_desert"):
        SeafarersGame("base", 3, seed=1, board_seed=1, random_desert=True)


@pytest.mark.parametrize("backend", ["python", pytest.param("rust", marks=needs_native)])
def test_random_board_games_replay_and_verify_from_their_record(backend):
    env = play(headless.make_env("base", 3, backend=backend, max_steps=500, board_seed=4242), 8, players=3)
    record = env.replay_record()
    assert record["board_seed"] == 4242
    assert type(env).replay(record).fingerprint() == env.fingerprint()
    box = gs.analyze(gs.record_from_replay(record))
    assert box["status"] == "ok", box.get("reason")
    assert ("fingerprint" if backend == "python" else "native_fingerprint") in box["verified"]
    assert box["game"]["board"]["board_seed"] == 4242
    # The board seed is part of the game: the same decisions on another board do not reproduce.
    other = gs.analyze(gs.record_from_replay({**record, "board_seed": 4243}))
    assert other["status"] == "unreproducible"
    assert gs.record_from_replay(record).key() != gs.record_from_replay({**record, "board_seed": 4243}).key()


def test_headless_rows_carry_the_board_seed_and_optional_timing():
    row = headless.play_game(3, ["weighted", "random", "random"], board_seed=12, timing=True, max_steps=300)
    assert row["board_seed"] == 12 and row["stats"]["status"] == "ok"
    assert row["stats"]["game"]["board"]["board_seed"] == 12
    assert [entry["decisions"] for entry in row["timing"]] == [
        sum(1 for d in headless.play_game(3, ["weighted", "random", "random"], board_seed=12, keep_replay=True,
                                          max_steps=300, stats=False)["replay"]["decisions"] if d["player"] == seat)
        for seat in range(3)]
    for entry in row["timing"]:
        assert set(entry) == {"decisions", "total", "p50", "p95", "max"}
        assert 0 <= entry["p50"] <= entry["p95"] <= entry["max"] <= entry["total"]
