"""Experiment framework: seeded random boards, spec validation, resumable runs and the standard report."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

from catan_engine import game_stats as gs
from catan_engine import headless
from catan_engine.model import Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import SeafarersGame

ROOT = Path(__file__).resolve().parents[1]
IN_GIT = (ROOT / ".git").exists()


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

# Captured on a clean export of main at 5d12cd3 (Base sea ring), which has no board_seed at all; this
# branch must match it byte for byte. Weighted policies, seed 11, 400-decision cap.
# (scenario, players, C&K, backend) -> (state fingerprint, sha256 of the sorted replay record JSON).
GOLDEN = {
    ('base', 3, False, 'python'): ('246e3b96e085be766b947b35cabe4d48289cc9b1cf89cd27851d1568567f23a1',
                                   'abbb7eef93a7508415e3c469d4e219e9652d80b41dfa53cbffe3aa84ad4e27f7'),
    ('base', 4, False, 'python'): ('1caae18f3403c8a69ffaa442275de61a358f1ac9a79d1b1859997f0e5ae02c54',
                                   '6f442f070d5962c12dd4bb08685a0549df0da91aa65b92a25bb785725fced680'),
    ('new-shores', 4, False, 'python'): ('13e44a6f1b19cc3f4e2a554ada95781a1ad3bfac01f700ccd0407f0b1651659d',
                                         'fe0d0bb338399a7e9611282886a93c4bd67fa255319486609027a0411c2777ac'),
    ('base', 3, True, 'python'): ('e1a3753fa04a2914ff9ee7c8c8420e65c06e0212b1223dada02eb1811c684a27',
                                  '3a90719265768d156d3c31b987c80ef7e940e3c868670562ab880d1965465965'),
    ('base', 5, False, 'python'): ('6774334e34b954ba40011e511a2703838a38fa064efbe83520ac699ec2e15b46',
                                   '85fc177abc75a7d8b395aedd684fac4d49a65a0fed77eedd958939d52782141b'),
    # Native state JSON gained building_order/route_order on 2026-10-08 (docs/benchmarks/
    # engine-divergence-2026-10-08.md); the 400 decisions are unchanged and equal the Python
    # case's, only the native fingerprint (and so the record sha) moved from 331e754e.../ae5f4814....
    ('base', 3, False, 'rust'): ('d70ac8d2eb86742b0324ecdf607bc0ee2909e1af8c1c6cf5cd55781f98a5a22d',
                                 'a98b233363ebd881d2b04548939ad860faad5f359bc948ad71f369bc35531611'),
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
        "3f972a2759bced56659c96f76714a10adfaba9ba589458a042e8c2785e19e38c")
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
    for scenario, players in (("fog-islands", 3), ("through-the-desert", 4), ("new-shores", 5)):
        with pytest.raises(ValueError, match="only available for base"):
            SeafarersGame(scenario, players, seed=1, board_seed=1)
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


# ---------- specs ----------

from catan_engine import experiments as ex  # noqa: E402
from catan_engine import fingerprints as fp  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def experiments_home(tmp_path_factory):
    """Fingerprint cache and run index go to a temporary experiments directory."""
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("home")
        patch.setenv(ex.HOME_ENV, str(home))
        patch.delenv(ex.INDEX_ENV, raising=False)
        yield home


def spec(**overrides):
    base = {"name": "t", "question": "Does it run?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "max_steps": 5000},
            "boards": {"mode": "random", "count": 2, "seed": 7},
            "lineup": ["builder", "weighted", "random"], "record": {"replays": True, "decision_timing": True}}
    return {**base, **overrides}


def test_spec_validation_rejects_problems_before_any_game():
    assert ex.validate(spec()) == []
    errors = ex.validate({**spec(), "colour": "red", "rules": {"scenario": "base", "players": 4, "speed": 1},
                          "boards": {"mode": "random", "count": 0, "seed": 1, "shape": "x"},
                          "lineup": ["builder", "nobody", "random"], "record": {"replays": "yes"},
                          "primary_metric": "elo", "artifacts": ["no/such/file.npz"]})
    for expected in ("unknown key 'colour'", "unknown rules key 'speed'", "unknown boards key 'shape'",
                     "lineup has 3 policies for 4 players", "unknown policy 'nobody'", "record.replays must be",
                     "primary_metric must be one of", "boards.count must be a positive integer",
                     "artifact 'no/such/file.npz' is not a file"):
        assert any(expected in error for error in errors), (expected, errors)
    seafarers = ex.validate(spec(rules={"scenario": "fog-islands", "players": 3},
                                 boards={"mode": "random", "count": 1, "seed": 1}))
    assert any("only available for base" in error for error in seafarers)
    assert ex.validate(spec(rules={"scenario": "new-shores", "players": 3}, boards={"count": 1, "seed": 1})) == []
    assert any("boards.mode must be" in e for e in ex.validate(spec(boards={"mode": "hex", "count": 1, "seed": 1})))
    assert any("question" in e for e in ex.validate({k: v for k, v in spec().items() if k != "question"}))
    with pytest.raises(ex.SpecError) as raised:
        ex.resolve(spec(lineup=["builder", "random"]))
    assert "lineup has 2 policies for 3 players" in str(raised.value)


def test_resolution_makes_every_rule_explicit_and_seeds_deterministic():
    resolved = ex.resolve(spec())
    assert resolved["rules"] == {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                                 "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000}
    assert resolved["boards"] == {"mode": "random", "count": 2, "seed": 7, "algorithm": "terrain-and-numbers-v1"}
    assert (resolved["dice_per_board"], resolved["seating"], resolved["backend"]) == (1, "all_rotations", "python")
    policies = resolved["code"]["policies"]
    # The Builder's hash covers what it imports, found by building it in a fresh process.
    assert {"catan_engine.builder", "catan_engine.builder_features", "catan_engine.seafarers"} <= set(
        policies["builder"]["modules"])
    assert "catan_engine.builder" not in policies["random"]["modules"]
    assert len({p["policy_hash"] for p in policies.values()}) == 3 and policies["builder"]["models_sha256"]
    assert resolved["seeds"]["pythonhashseed"] == "0"
    tasks = ex.expand(resolved)
    assert resolved["tasks"] == len(tasks) == 6 and tasks == ex.expand(resolved)
    assert [t["task_id"] for t in tasks[:3]] == ["b0-d0-r0", "b0-d0-r1", "b0-d0-r2"]
    assert len({t["board_seed"] for t in tasks}) == 2 and len({t["seed"] for t in tasks}) == 2
    assert tasks[1]["seats"] == ["random", "builder", "weighted"]  # rotation 1: the first policy sits in seat 1
    bigger = ex.expand(ex.resolve(spec(boards={"count": 3, "seed": 7}, dice_per_board=2)))
    assert [t for t in bigger if t["board_index"] < 2 and t["dice_index"] == 0] == tasks  # extending keeps tasks
    assert len({t["seed"] for t in bigger}) == 6
    assert ex.resolve(spec(lineup=["random"] * 3))["tasks"] == 2  # identical seatings are played once
    assert ex.resolve(spec(seating="fixed"))["tasks"] == 2
    # Identity: explicit defaults and key order do not matter; any condition does.
    same = ex.resolve({**spec(rules={"players": 3, "max_steps": 5000, "scenario": "base", "target_vp": None,
                                     "domestic_trade": True}), "dice_per_board": 1})
    assert same["identity"] == resolved["identity"]
    assert ex.resolve(spec(rules={"scenario": "base", "players": 3, "max_steps": 4000}))["identity"] != (
        resolved["identity"])
    scenario = ex.resolve(spec(boards={"mode": "scenario", "count": 2, "seed": 7}))
    assert all(t["board_seed"] is None for t in ex.expand(scenario))


# ---------- running, resuming, reporting, verifying ----------

def rows_of(directory):
    import gzip
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


@pytest.fixture(scope="module")
def parallel_run(tmp_path_factory):
    """Six Builder/weighted/random games on two random boards, three workers."""
    directory = tmp_path_factory.mktemp("experiment") / "parallel"
    result = ex.run(spec(), directory, workers=3)
    return directory, result


def test_rows_carry_tasks_box_scores_replays_and_timing(parallel_run):
    directory, result = parallel_run
    assert (result["run"], result["skipped"], result["tasks"]) == (6, 0, 6)
    rows = rows_of(directory)
    assert [row["task_id"] for row in rows] == [t["task_id"] for t in ex.expand(ex.resolve(spec()))]
    for row in rows:
        assert row["outcome"] == "completed" and row["stats"]["status"] == "ok", row.get("error")
        assert row["board_seed"] is not None and row["stats"]["game"]["board"]["board_seed"] == row["board_seed"]
        assert "fingerprint" in row["stats"]["verified"]
        assert (directory / row["replay_file"]).exists() and "replay" not in row
        assert len(row["timing"]) == 3 and row["stats"]["seats"][0]["rounds"]
        hashes = json.loads((directory / "spec.json").read_text())["code"]["policies"]
        assert row["policy_hashes"] == [hashes[name]["policy_hash"] for name in row["seats"]]
    stored = json.loads((directory / "spec.json").read_text())
    assert stored["question"] == "Does it run?" and stored["provenance"]["runs"][0]["finished"]
    assert stored["provenance"]["runs"][0]["workers"] == 3 and stored["tasks"] == 6
    git = stored["provenance"]["git"]  # dirty runs are allowed and marked, with the dirty paths under src/
    assert set(git) == {"commit", "dirty", "dirty_src"}
    assert isinstance(git["dirty_src"], list) or not IN_GIT  # None outside a git checkout


def test_one_worker_gives_identical_rows_and_report(parallel_run, tmp_path):
    directory, _ = parallel_run
    ex.run(spec(), tmp_path / "serial", workers=1)
    assert ex.comparable(rows_of(tmp_path / "serial")) == ex.comparable(rows_of(directory))
    serial, parallel = ex.build_report(tmp_path / "serial"), ex.build_report(directory)
    for report in (serial, parallel):
        report["header"].pop("provenance")
    assert ex.comparable(serial) == ex.comparable(parallel)


def test_report_rebuilds_identically_with_every_section(parallel_run):
    directory, _ = parallel_run
    first = ex.write_report(directory)
    text = (directory / "report.md").read_text()
    second = ex.write_report(directory)
    assert ex.comparable(json.loads((directory / "report.json").read_text())) == ex.comparable(first)
    assert ex.comparable(first) == ex.comparable(second) and (directory / "report.md").read_text() == text
    assert set(first) >= {"header", "warnings", "integrity", "strength", "competitiveness", "seat_position",
                          "per_board", "box_score", "placements", "trades", "trajectories", "dice", "timing", "games"}
    assert first["integrity"]["checks"] == {"unattributed_cards": 0, "bank_unattributed_cards": 0,
                                            "waterfall_mismatches": 0, "unreconciled_games": 0}
    strength = first["strength"]["policies"]
    assert sum(p["wins"] for p in strength.values()) == 6 and strength["builder"]["seat_games"] == 6
    assert first["strength"]["bootstrap"]["boards"] == 2 and set(first["strength"]["pairs"]) == {
        "builder - random", "builder - weighted", "random - weighted"}
    assert [b["board_index"] for b in first["per_board"]] == [0, 1] and first["warnings"] == []
    weighted = first["trades"]["policies"]["weighted"]  # strict leader and tied leader are reported apart
    assert {"traded_with_leader_rate", "traded_with_tied_leader_rate"} <= set(weighted) and "| tied leader |" in text
    builder = f"builder@{first['header']['policy_hashes']['builder']}"
    assert f"| {builder} | 6 | 6 | 100.0% |" in text and f"{builder} wins" in text
    assert text.index("## Strength") < text.index("## Competitiveness") < text.index("## Seat position")
    for heading in ("## Integrity", "## Strength", "## Competitiveness", "## Seat position", "## Per board", "## Box score",
                    "## Placements", "## Trades", "## Trajectories", "## Dice", "## Timing"):
        assert heading in text


def test_rerun_resumes_and_a_changed_spec_is_refused(parallel_run, tmp_path):
    directory, _ = parallel_run
    lines = len(ex.read_index())
    again = ex.run(spec(), directory, workers=2)
    assert (again["run"], again["skipped"]) == (0, 6) and len(ex.read_index()) == lines  # nothing new to index
    with pytest.raises(ex.ExperimentError, match="different experiment.*rules"):
        ex.run(spec(rules={"scenario": "base", "players": 3, "max_steps": 4999}), directory)
    with pytest.raises(ex.ExperimentError, match="not an experiment directory"):
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "notes.txt").write_text("x")
        ex.run(spec(), tmp_path / "other")
    # A stopped run: two rows merged, one in the partial file, and a line cut short.
    import shutil
    stopped = tmp_path / "stopped"
    shutil.copytree(directory, stopped)
    rows = rows_of(directory)
    ex._write_archive(stopped, rows[:2])
    (stopped / "games.partial.jsonl").write_text(json.dumps(rows[2]) + "\n" + json.dumps(rows[3])[:50])
    resumed = ex.run(spec(), stopped, workers=2)
    assert (resumed["run"], resumed["skipped"]) == (3, 3)
    assert len(rows_of(stopped)) == 6 and not (stopped / "games.partial.jsonl").exists()
    assert ex.comparable(rows_of(stopped)) == ex.comparable(rows)
    assert len(json.loads((stopped / "spec.json").read_text())["provenance"]["runs"]) == 3


def test_verify_rereplays_every_game_and_catches_tampering(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    assert ex.verify(directory, workers=2) | {"problems": []} == {"games": 6, "ok": 6, "failed": 0, "skipped": 0,
                                                                  "problems": []}
    tampered = tmp_path / "tampered"
    shutil.copytree(directory, tampered)
    rows = rows_of(directory)
    rows[4]["stats"]["seats"][1]["outcome"]["vp"] += 1
    ex._write_archive(tampered, rows)
    result = ex.verify(tampered, workers=2)
    assert (result["ok"], result["failed"]) == (5, 1) and result["problems"][0]["task_id"] == rows[4]["task_id"]
    # experiment directories are game_stats archives too
    records = [r for r in gs.load_records(directory) if isinstance(r, gs.GameRecord)]
    assert len(records) == 6 and all(r.board_seed is not None for r in records)


def test_single_fixed_layout_is_flagged(tmp_path):
    fixed = spec(boards={"mode": "scenario", "count": 1, "seed": 3}, lineup=["weighted", "random", "random"],
                 rules={"scenario": "base", "players": 3, "max_steps": 80}, seating="fixed")
    ex.run(fixed, tmp_path / "fixed", workers=1)
    report = ex.write_report(tmp_path / "fixed")
    assert any("single fixed layout" in warning for warning in report["warnings"])
    assert report["integrity"]["truncated"] == 1 and report["strength"]["policies"]["weighted"]["wins"] == 0
    assert "single fixed layout" in (tmp_path / "fixed" / "report.md").read_text()


def test_cli_run_report_verify(tmp_path):
    import subprocess
    import sys
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec(boards={"count": 1, "seed": 5}, seating="fixed")))
    import os
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", ex.HOME_ENV: os.environ[ex.HOME_ENV]}
    command = [sys.executable, "-m", "catan_engine.experiments"]
    first = subprocess.run([*command, "run", str(path), "--output", str(tmp_path / "out"), "--workers", "1"],
                           capture_output=True, text=True, env=env, timeout=300)
    assert first.returncode == 0, first.stderr
    assert first.stdout.startswith("# Experiment: t") and "## Strength" in first.stdout
    again = subprocess.run([*command, "run", str(path), "--output", str(tmp_path / "out")],
                           capture_output=True, text=True, env=env, timeout=300)
    assert again.returncode == 0 and "0 new games, 1 already finished" in again.stderr
    report = subprocess.run([*command, "report", str(tmp_path / "out")], capture_output=True, text=True, env=env)
    assert report.returncode == 0 and report.stdout == again.stdout  # same games, same report
    checked = subprocess.run([*command, "verify", str(tmp_path / "out")], capture_output=True, text=True, env=env)
    assert checked.returncode == 0 and "ok 1 | failed 0" in checked.stdout
    path.write_text(json.dumps(spec(lineup=["builder"])))
    invalid = subprocess.run([*command, "run", str(path)], capture_output=True, text=True, env=env)
    assert invalid.returncode == 2 and "lineup has 1 policies for 3 players" in invalid.stderr


# ---------- review fixes ----------

def test_scenario_player_counts_and_seed_collisions_are_spec_errors(monkeypatch):
    errors = ex.validate(spec(rules={"scenario": "oceania", "players": 5}, boards={"count": 1, "seed": 1},
                              lineup=["random"] * 5))
    assert any("rules.players must be one of 3, 4 for this scenario" in e for e in errors)
    monkeypatch.setattr(ex.hashlib, "sha256", lambda data: hashlib.new("sha256", b"same"))
    with pytest.raises(ex.SpecError, match="same seed"):
        ex.expand({**ex.resolve(spec()), "dice_per_board": 2})


def test_identity_covers_game_code_but_not_report_code():
    resolved = ex.resolve(spec())
    assert resolved["row_schema"] == ex.ROW_SCHEMA
    assert "experiments.py" not in resolved["code"]["source_fingerprints"]
    assert {"headless.py", "game_stats.py", "seafarers.py"} <= set(resolved["code"]["source_fingerprints"])
    assert not any(name in ex.ORCHESTRATION for p in resolved["code"]["policies"].values() for name in p["modules"])


def test_policy_hash_follows_imported_code_outside_the_engine(tmp_path, monkeypatch):
    (tmp_path / "shared_strategy.py").write_text("FAVOR = True\n")
    (tmp_path / "probe_policy_pkg.py").write_text(
        "from catan_engine.rl import RandomPolicy\nimport shared_strategy\n\n"
        "def factory(seed):\n    return RandomPolicy(seed, favor_building=shared_strategy.FAVOR)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    lineup = ["probe_policy_pkg:factory", "random", "random"]
    first = ex.resolve(spec(lineup=lineup))["code"]["policies"]["probe_policy_pkg:factory"]
    assert {"probe_policy_pkg", "shared_strategy"} <= set(first["modules"])
    (tmp_path / "shared_strategy.py").write_text("FAVOR = False\n")  # same process: the cache must notice
    second = ex.resolve(spec(lineup=lineup))["code"]["policies"]["probe_policy_pkg:factory"]
    assert second["policy_hash"] != first["policy_hash"]


def test_strength_uses_decided_games_and_honest_intervals(parallel_run, tmp_path):
    directory, _ = parallel_run
    report = ex.build_report(directory)
    assert report["strength"]["games"] == 6 and report["strength"]["truncated_games"] == 0
    one_board = tmp_path / "one"
    ex.run(spec(boards={"count": 1, "seed": 7}, lineup=["builder", "random", "random"]), one_board, workers=3)
    strength = ex.build_report(one_board)["strength"]
    assert strength["bootstrap"]["draws"] == 0 and strength["policies"]["builder"]["win_rate_board_bootstrap95"] is None
    assert strength["policies"]["builder"]["win_rate_wilson95"] is not None
    assert strength["policies"]["random"]["win_rate_wilson95"] is None  # two seats per game: not independent


def test_verify_fails_a_missing_or_corrupt_replay_without_stopping(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    broken = tmp_path / "broken"
    shutil.copytree(directory, broken)
    rows = rows_of(broken)
    (broken / rows[0]["replay_file"]).unlink()
    (broken / rows[1]["replay_file"]).write_bytes(b"\x1f\x8b not gzip")
    result = ex.verify(broken, workers=2)
    assert (result["ok"], result["failed"]) == (4, 2)
    assert all("unreadable replay" in p["reason"] for p in result["problems"])
    assert not list((directory / "replays").glob("*.tmp"))


def test_random_board_records_name_their_board_algorithm():
    env = play(headless.make_env("base", 3, max_steps=60, board_seed=3), 2, players=3)
    record = env.replay_record()
    assert record["board_algorithm"] == "terrain-and-numbers-v1"
    other = {**record, "board_algorithm": "terrain-and-numbers-v0"}
    with pytest.raises(ValueError, match="board algorithm"):
        SeafarersEnv.replay(other)
    assert gs.analyze(gs.record_from_replay(record))["status"] == "ok"
    with pytest.raises(gs.Unsupported, match="board algorithm"):
        gs.record_from_replay(other)


# ---------- policy versions: behaviour fingerprints, the run index, official runs ----------

def test_rules_ids_round_trip():
    for text in ("base3p", "base4p-ck", "new-shores5p-notrade-classic"):
        assert fp.rules_id(fp.parse_rules_id(text)) == text
    with pytest.raises(ValueError, match="unknown rules"):
        fp.parse_rules_id("chess2p")
    for impossible in ("oceania5p", "base3p-classic"):
        with pytest.raises(ValueError, match="unsupported rules"):
            fp.parse_rules_id(impossible)


def test_committed_banks_regenerate_and_fingerprints_are_deterministic():
    bank = json.loads((ROOT / "experiments" / "banks" / "base3p.json").read_text())
    assert bank["id"] == fp.bank_id(bank) and len(bank["positions"]) == 100 and not bank["ad_hoc"]
    assert Counter(p["phase"] for p in bank["positions"]) == {"setup": 20, "early": 30, "mid": 30, "late": 20}
    first = fp.fingerprint(["builder", "weighted", "jev"], bank, workers=4)  # every position's state check passes
    again = fp.fingerprint(["builder"], bank, workers=2)
    assert first["builder"]["behavior_hash"] == again["builder"]["behavior_hash"]
    assert first["builder"]["errors"] == 0 and len(first["builder"]["positions"]) == 100
    assert first["builder"]["behavior_hash"] != first["weighted"]["behavior_hash"]
    assert "skipped" in first["jev"]  # a decision would be a paid request
    same = fp.diff({**first["builder"], "policy_hash": "a"}, {**again["builder"], "policy_hash": "b"})
    assert same["agreement"] == 1.0 and not same["differing"]
    other = fp.diff({**first["builder"], "policy_hash": "a"}, {**first["weighted"], "policy_hash": "b"})
    assert other["agreement"] < 1 and set(other["phases"]) == {"setup", "early", "mid", "late"}
    assert sum(p["positions"] for p in other["phases"].values()) == 100
    assert "% agreement" in fp.format_diff(other)


def test_a_ruleset_without_a_committed_bank_gets_an_ad_hoc_one(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "REFERENCE_GAMES", 2)
    rules = fp.parse_rules_id("base3p-notrade")
    found = fp.cached_fingerprints({"random": "r0"}, rules, cache=tmp_path, workers=2)["random"]
    assert found["bank_ad_hoc"] and found["bank"].startswith("base3p-notrade-v1-")
    assert (tmp_path / "banks" / "base3p-notrade.json").exists() and len(found["positions"]) == 20
    monkeypatch.setattr(fp, "fingerprint", lambda *a, **k: pytest.fail("cached by (policy_hash, bank)"))
    assert fp.cached_fingerprints({"random": "r0"}, rules, cache=tmp_path)["random"] == found
    # A cut cache entry is a miss, recomputed, never an error.
    entry = next(tmp_path.glob("random@r0__*.json"))
    entry.write_text(entry.read_text()[:40])
    monkeypatch.undo()
    monkeypatch.setattr(fp, "REFERENCE_GAMES", 2)
    assert fp.cached_fingerprints({"random": "r0"}, rules, cache=tmp_path, workers=2)["random"] == found
    assert not list(tmp_path.rglob("*.tmp"))


def test_runs_record_behaviour_status_and_an_index_line(parallel_run, experiments_home):
    directory, result = parallel_run
    stored = json.loads((directory / "spec.json").read_text())
    behavior = stored["behavior"]
    assert set(behavior) == {"builder", "weighted", "random"} and behavior["builder"]["bank"].startswith("base3p-v1-")
    assert behavior["builder"]["bank_ad_hoc"] is False
    assert list((experiments_home / ".fingerprints").glob("builder@*__base3p-v1-*.json"))
    run = stored["provenance"]["runs"][0]
    assert run["status"] == "exploratory" and "spec file not committed" in run["status_reason"]
    report = result["report"]
    assert report["header"]["status"]["status"] == "exploratory"
    text = (directory / "report.md").read_text()
    assert f"builder@{stored['code']['policies']['builder']['policy_hash']} {behavior['builder']['behavior_hash']}" in text
    entries = [e for e in ex.read_index() if e["directory"] == str(directory.resolve())]
    assert entries and entries[0]["rules"] == "base3p" and entries[0]["games"] == 6
    builder = next(p for p in entries[0]["policies"] if p["name"] == "builder")
    assert builder["behavior_hash"] == behavior["builder"]["behavior_hash"] and builder["win_rate"] == 1.0
    assert builder["interval"] == "board bootstrap" and len(builder["excess_ci95"]) == 2


@pytest.mark.skipif(not IN_GIT, reason="needs a git checkout")
def test_official_needs_clean_src_and_a_committed_spec():
    committed = "experiments/specs/smoke-base3p.json"
    assert ex._status({"dirty_src": []}, str(ROOT / committed)) == ("official", "clean src/ and committed spec")
    assert ex._status({"dirty_src": ["src/catan_engine/builder.py"]}, str(ROOT / committed))[0] == "exploratory"
    assert ex._status({"dirty_src": []}, None) == ("exploratory", "spec file not committed")


def test_index_lists_runs_and_flags_one_name_with_several_hashes(tmp_path):
    def entry(name, policy_hash, rules="base3p"):
        return {"name": name, "finished": "2026-10-06T00:00:00+00:00", "status": "exploratory", "rules": rules,
                "games": 6, "policies": [{"name": "builder", "policy_hash": policy_hash, "behavior_hash": "b" * 12,
                                          "win_rate": 0.5, "excess": 0.1667, "excess_ci95": [0.1, 0.2]}]}
    path = tmp_path / "index.jsonl"
    for item in (entry("one", "aaaaaaaaaaaa"), entry("two", "bbbbbbbbbbbb"), entry("three", "cccccccccccc", "base4p")):
        ex.append_index(item, path)
    text = ex.format_index(ex.read_index(path), policy="builder", rules="base3p")
    assert "*builder@aaaaaaaaaaaa" in text and "*builder@bbbbbbbbbbbb" in text and "three" not in text
    assert "builder has 2 versions here" in text
    assert "builder has" not in ex.format_index(ex.read_index(path), rules="base4p")


def test_resume_refusal_names_the_policy_whose_code_changed(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    changed = tmp_path / "changed"
    shutil.copytree(directory, changed)
    stored = json.loads((changed / "spec.json").read_text())
    old = stored["code"]["policies"]["builder"]["policy_hash"]
    stored["code"]["policies"]["builder"]["policy_hash"] = "000000000000"
    stored["identity"] = ex.identity(stored)
    (changed / "spec.json").write_text(json.dumps(stored))
    with pytest.raises(ex.ExperimentError, match=f"policy code changed since the run started: builder 000000000000 -> {old}"):
        ex.run(spec(), changed)


# ---------- Sol review: probe coverage and policy identity ----------

PROBE_GAME = {"backend": "python", "scenario": "base", "players": 3, "cities_knights": False}


def test_the_probe_plays_past_setup_so_lazy_imports_count(tmp_path, monkeypatch):
    (tmp_path / "late_helper.py").write_text("VALUE = 1\n")
    (tmp_path / "lazy_policy.py").write_text(
        "from catan_engine.rl import RandomPolicy\n\n"
        "class Lazy(RandomPolicy):\n"
        "    def choose_action(self, observation):\n"
        "        if not observation['view']['phase'].startswith('setup'):\n"
        "            import late_helper  # first needed in the main game\n"
        "        return super().choose_action(observation)\n\n"
        "def factory(seed):\n    return Lazy(seed)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    probe = ex._probe_processes(["lazy_policy:factory"], PROBE_GAME)[0]
    assert "late_helper" in probe["modules"] and probe["probe_error"] is None
    assert probe["decisions_after_setup"] > 0


@needs_native
def test_search_policy_native_simulator_is_in_its_hash():
    probe = ex._probe_processes(["catan_engine.expansion_mcts:SearchPolicy"], PROBE_GAME)[0]
    assert "catan_engine._catan_native" in probe["modules"]


def test_catan_environment_and_files_read_are_part_of_the_policy_hash(tmp_path, monkeypatch):
    import uuid
    scratch = ROOT / "work" / f"test-probe-{uuid.uuid4().hex[:8]}"  # temp dirs are never hashed
    scratch.mkdir(parents=True)
    weights, other = scratch / "weights.json", scratch / "other.json"
    weights.write_text('{"w": 1}')
    try:
        (tmp_path / "file_policy.py").write_text(
            "import json, os\nfrom catan_engine.rl import RandomPolicy\n\n"
            "def factory(seed):\n"
            "    json.loads(open(os.environ['CATAN_TEST_WEIGHTS']).read())\n"
            "    return RandomPolicy(seed)\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setenv("CATAN_TEST_WEIGHTS", str(weights))
        lineup = ["file_policy:factory", "random", "random"]
        first = ex.resolve(spec(lineup=lineup))["code"]["policies"]["file_policy:factory"]
        key = str(weights.relative_to(ROOT))
        assert first["environment"] == {"CATAN_TEST_WEIGHTS": key}
        assert first["files_read"] == {key: hashlib.sha256(b'{"w": 1}').hexdigest()}
        weights.write_text('{"w": 2}')  # a new checkpoint at the same path
        second = ex.resolve(spec(lineup=lineup))["code"]["policies"]["file_policy:factory"]
        assert second["policy_hash"] != first["policy_hash"]
        other.write_text('{"w": 2}')
        monkeypatch.setenv("CATAN_TEST_WEIGHTS", str(other))  # the same bytes elsewhere: the variable still counts
        third = ex.resolve(spec(lineup=lineup))["code"]["policies"]["file_policy:factory"]
        assert third["policy_hash"] != second["policy_hash"]
        # The experiments' own variables are orchestration, not policy configuration.
        random_hash = ex.resolve(spec())["code"]["policies"]["random"]["policy_hash"]
        monkeypatch.setenv(ex.INDEX_ENV, str(tmp_path / "elsewhere.jsonl"))
        assert ex.resolve(spec())["code"]["policies"]["random"]["policy_hash"] == random_hash
    finally:
        import shutil
        shutil.rmtree(scratch)


def test_banks_are_validated_and_the_cache_key_includes_the_evaluator(tmp_path, monkeypatch):
    bank = json.loads((ROOT / "experiments" / "banks" / "base3p.json").read_text())
    bank["positions"][0]["step"] += 1  # edited by hand, id left alone
    monkeypatch.setattr(fp, "BANK_DIR", tmp_path / "banks")
    (tmp_path / "banks").mkdir()
    (tmp_path / "banks" / "base3p.json").write_text(json.dumps(bank))
    with pytest.raises(ValueError, match="does not match its content"):
        fp.load_bank(fp.parse_rules_id("base3p"), cache=tmp_path / "cache")
    monkeypatch.setattr(fp, "BANK_DIR", ROOT / "experiments" / "banks")
    calls = []
    real = fp.fingerprint
    monkeypatch.setattr(fp, "fingerprint", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = fp.cached_fingerprints({"random": "r1"}, fp.parse_rules_id("base3p"), cache=tmp_path / "cache")
    assert first["random"]["evaluator"] == fp.EVALUATOR and len(calls) == 1
    fp.cached_fingerprints({"random": "r1"}, fp.parse_rules_id("base3p"), cache=tmp_path / "cache")
    assert len(calls) == 1  # cached
    monkeypatch.setattr(fp, "EVALUATOR", "0" * 8)  # a changed evaluator never reuses old results
    fp.cached_fingerprints({"random": "r1"}, fp.parse_rules_id("base3p"), cache=tmp_path / "cache")
    assert len(calls) == 2


def test_trajectories_carry_finished_games_forward(parallel_run):
    directory, _ = parallel_run
    report = ex.build_report(directory)
    builder = report["trajectories"]["builder"]
    assert all(point["games"] == 6 for point in builder)  # every completed seat-game, every round
    running = [point["running"] for point in builder]
    assert running == sorted(running, reverse=True) and running[-1] < 6  # fast wins stop running
    seats = [seat for row in rows_of(directory) for seat in row["stats"]["seats"] if seat["label"] == "builder"]
    last = builder[-1]["round"]
    states = [next((x for x in seat["rounds"] if x["round"] == last), seat["final_state"]) for seat in seats]
    assert builder[-1]["vp"] == round(sum(x["vp"] for x in states) / len(states), 4)
    assert sum(x is seat["final_state"] for x, seat in zip(states, seats)) == 6 - builder[-1]["running"]
    assert all(seat["final_state"]["vp"] >= 10 for seat in seats)  # the Builder won all six: winners carry 10+
    assert "finished games keep their final state" in (directory / "report.md").read_text()


def test_placement_trade_and_dice_summaries_keep_truncated_games_apart(tmp_path):
    capped = spec(boards={"count": 2, "seed": 7}, lineup=["builder", "weighted", "random"],
                  rules={"scenario": "base", "players": 3, "max_steps": 300})
    ex.run(capped, tmp_path / "capped", workers=3)
    rows = rows_of(tmp_path / "capped")
    truncated = sum(row["outcome"] == "truncated" for row in rows)
    completed = len(rows) - truncated
    assert truncated and completed, [row["outcome"] for row in rows]
    report = ex.build_report(tmp_path / "capped")
    assert report["placements"]["builder"]["seat_games"] == completed
    assert report["trades"]["policies"]["builder"]["seat_games"] == completed
    assert report["dice"]["games"] == completed
    stratum = report["truncated"]
    assert stratum["games"] == truncated
    assert stratum["placements"]["builder"]["seat_games"] == truncated
    assert stratum["trades"]["policies"]["builder"]["seat_games"] == truncated and stratum["dice"]["games"] == truncated
    assert f"Truncated games ({truncated}" in (tmp_path / "capped" / "report.md").read_text()


def test_resume_recomputes_the_stored_identity(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    edited = tmp_path / "edited"
    shutil.copytree(directory, edited)
    stored = json.loads((edited / "spec.json").read_text())
    stored["rules"]["max_steps"] = 4000  # identity left as it was
    (edited / "spec.json").write_text(json.dumps(stored))
    with pytest.raises(ex.ExperimentError, match="spec.json was edited"):
        ex.run(spec(), edited)


def _tampered_copy(directory, target, change):
    import shutil
    shutil.copytree(directory, target)
    rows = rows_of(target)
    change(rows)
    ex._write_archive(target, rows)
    return rows


def test_resume_and_verify_check_every_row_against_its_task(parallel_run, tmp_path):
    directory, _ = parallel_run

    def wrong_seed(rows):
        rows[2]["seed"] += 1
    _tampered_copy(directory, tmp_path / "seed", wrong_seed)
    with pytest.raises(ex.ExperimentError, match="b0-d0-r2: seed"):
        ex.run(spec(), tmp_path / "seed")
    result = ex.verify(tmp_path / "seed", workers=2)
    assert result["failed"] == 1 and "seed" in result["problems"][0]["reason"]

    def foreign(rows):
        rows[0]["task_id"] = "b9-d0-r0"
    _tampered_copy(directory, tmp_path / "foreign", foreign)
    with pytest.raises(ex.ExperimentError, match="b9-d0-r0: not a task of this experiment"):
        ex.run(spec(), tmp_path / "foreign")

    def other_hash(rows):
        rows[1]["policy_hashes"][0] = "000000000000"
    _tampered_copy(directory, tmp_path / "hash", other_hash)
    assert ex.verify(tmp_path / "hash", workers=2)["failed"] == 1

    import gzip
    import shutil
    shutil.copytree(directory, tmp_path / "replay")
    row = rows_of(tmp_path / "replay")[3]
    path = tmp_path / "replay" / row["replay_file"]
    replay = json.loads(gzip.decompress(path.read_bytes()))
    path.write_bytes(gzip.compress(json.dumps({**replay, "max_steps": 99}).encode()))
    with pytest.raises(ex.ExperimentError, match=f"{row['task_id']}: replay max_steps"):
        ex.run(spec(), tmp_path / "replay")
    assert ex.verify(tmp_path / "replay", workers=2)["failed"] == 1


@pytest.mark.skipif(not IN_GIT, reason="needs a git checkout")
def test_official_needs_the_run_spec_to_equal_the_committed_file():
    path = ROOT / "experiments" / "specs" / "smoke-base3p.json"
    committed = json.loads(path.read_text())
    assert ex._status({"dirty_src": []}, str(path), committed)[0] == "official"
    changed = {**committed, "boards": {**committed["boards"], "count": 1}}
    assert ex._status({"dirty_src": []}, str(path), changed) == (
        "exploratory", "spec differs from the committed file")


def test_no_op_invocations_do_not_change_the_status():
    runs = [{"status": "official", "status_reason": "clean src/ and committed spec", "tasks_run": 6},
            {"status": "exploratory", "status_reason": "spec file not committed", "tasks_run": 0}]
    assert ex._run_status({"provenance": {"runs": runs}})[0] == "official"
    runs[1]["tasks_run"] = 1  # it played a game: now it counts
    assert ex._run_status({"provenance": {"runs": runs}}) == ("exploratory", "spec file not committed")
    assert ex._run_status({"provenance": {"runs": [{**runs[0], "tasks_run": 0}]}})[0] == "exploratory"


# ---------- Sol review 2: probe identity details, interrupted runs, legacy rows ----------

def test_installed_packages_are_hashed_by_distribution_and_version(tmp_path, monkeypatch):
    import importlib.metadata
    (tmp_path / "dist_policy.py").write_text(
        "import pluggy\nfrom catan_engine.rl import RandomPolicy\n\ndef factory(seed):\n    return RandomPolicy(seed)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    probe = ex._probe_processes(["dist_policy:factory"], PROBE_GAME)[0]
    assert probe["distributions"]["pluggy"] == importlib.metadata.version("pluggy")
    assert not any(name.startswith("pluggy") for name in probe["modules"])  # versions, not file bytes
    key = ("dist_policy:factory", "python", "base", 3, False)
    monkeypatch.setitem(ex._PROBES, key, probe)
    monkeypatch.setattr(ex, "_probe_current", lambda probe: True)
    before = ex.policy_hashes(["dist_policy:factory"], PROBE_GAME, [])["dist_policy:factory"]
    monkeypatch.setitem(ex._PROBES, key, {**probe, "distributions": {**probe["distributions"], "pluggy": "0.0.1"}})
    after = ex.policy_hashes(["dist_policy:factory"], PROBE_GAME, [])["dist_policy:factory"]
    assert after["policy_hash"] != before["policy_hash"] and after["distributions"]["pluggy"] == "0.0.1"


def test_only_files_opened_for_reading_count():
    assert ex._opened_for_reading(("x", "r", 0)) and ex._opened_for_reading(("x", "rb", 0))
    assert not ex._opened_for_reading(("x", "w", 0)) and not ex._opened_for_reading(("x", "r+", 0))
    assert ex._opened_for_reading(("x", None, os.O_RDONLY))
    assert not ex._opened_for_reading(("x", None, os.O_WRONLY | os.O_CREAT))  # os.open has no mode string
    assert not ex._opened_for_reading(("x", None, os.O_RDWR))
    assert not ex._opened_for_reading((3, "r", 0))  # a file descriptor, not a path


def test_pseudo_filesystems_and_temp_dirs_are_never_hashed():
    import tempfile
    for path in ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "/proc/self/status", "/dev/null",
                 "/run/user/1000/x", "/var/run/x", "/var/tmp/x", f"{tempfile.gettempdir()}/model.json"):
        assert ex._volatile(Path(path)), path
    assert not ex._volatile(ROOT / "src" / "catan_engine" / "models" / "builder-seafarers.json")


def test_a_checkout_inside_a_temp_dir_still_hashes_its_own_files(monkeypatch):
    import tempfile
    checkout = Path(tempfile.gettempdir()).resolve() / "export" / "catan"
    monkeypatch.setattr(ex, "ROOT", checkout)
    assert not ex._volatile(checkout / "src" / "catan_engine" / "models" / "builder-seafarers.json")
    assert ex._volatile(checkout.parent / "model.json")


def test_files_and_paths_are_keyed_independently_of_the_checkout_location():
    assert ex._portable(ROOT / "experiments" / "banks" / "base3p.json") == "experiments/banks/base3p.json"
    assert ex._portable(Path.home() / "models" / "w.json") == "~/models/w.json"
    assert ex._portable(Path("/opt/models/w.json")) == "/opt/models/w.json"
    assert ex._portable_environment({"CATAN_X": str(ROOT / "work" / "w.json"), "CATAN_Y": "fast"}) == {
        "CATAN_X": "work/w.json", "CATAN_Y": "fast"}


def test_a_policy_reading_a_checkpoint_in_the_repo_gets_a_portable_key(tmp_path, monkeypatch):
    import uuid
    data = ROOT / "work" / f"test-probe-{uuid.uuid4().hex[:8]}.json"
    data.parent.mkdir(exist_ok=True)
    data.write_text('{"w": 3}')
    try:
        (tmp_path / "repo_file_policy.py").write_text(
            "import os\nfrom catan_engine.rl import RandomPolicy\n\n"
            "def factory(seed):\n    open(os.environ['CATAN_TEST_CHECKPOINT']).read()\n    return RandomPolicy(seed)\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setenv("CATAN_TEST_CHECKPOINT", str(data))
        policy = ex.resolve(spec(lineup=["repo_file_policy:factory", "random", "random"]))["code"]["policies"][
            "repo_file_policy:factory"]
        relative = str(data.relative_to(ROOT))
        assert policy["files_read"] == {relative: hashlib.sha256(b'{"w": 3}').hexdigest()}
        assert policy["files_read_paths"] == {relative: str(data)}  # informational only
        assert policy["environment"] == {"CATAN_TEST_CHECKPOINT": relative}
    finally:
        data.unlink()


def test_an_interrupted_dirty_invocation_that_wrote_rows_keeps_the_directory_exploratory(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    copy = tmp_path / "interrupted"
    shutil.copytree(directory, copy)
    rows = rows_of(copy)
    first_id = json.loads((copy / "spec.json").read_text())["provenance"]["runs"][0]["id"]
    assert all(row["invocation"] == first_id for row in rows)
    stored = json.loads((copy / "spec.json").read_text())
    # As if a dirty invocation was stopped after flushing rows (tasks_run never written), then resumed clean.
    stored["provenance"]["runs"][0].update(status="exploratory", status_reason="1 dirty path(s) under src/",
                                           tasks_run=0, finished=None)
    stored["provenance"]["runs"].append({"id": "run-9", "status": "official", "tasks_run": 0,
                                         "status_reason": "clean src/ and committed spec"})
    assert ex._run_status(stored, rows) == ("exploratory", "1 dirty path(s) under src/")


def test_legacy_rows_without_final_state_make_trajectories_unavailable(parallel_run, tmp_path):
    import shutil
    directory, _ = parallel_run
    copy = tmp_path / "legacy"
    shutil.copytree(directory, copy)
    rows = rows_of(copy)
    for row in rows:
        for seat in row["stats"]["seats"]:
            seat.pop("final_state")
    rows[0]["stats"]["seats"][0]["rounds"] = []
    ex._write_archive(copy, rows)
    report = ex.write_report(copy)  # never crashes
    assert report["trajectories"]["builder"] is None
    assert report["trajectories_unavailable"]["builder"].startswith("6 seat-games")
    assert "unavailable" in (copy / "report.md").read_text()


# Land layouts of board seed 7 captured before Base had a sea ring (commit fd27fb8): sha256 of the land hexes'
# [id, terrain, number] in id order, and the robber hex. The land-only shuffle must keep them.
PRE_RING_BOARD_7 = {3: ("b38e4bb4a4521b787e92fba70ba54eabddefbf368dc43ec8e28911044ecef6a0", "h_q3_r3"),
                    4: ("b38e4bb4a4521b787e92fba70ba54eabddefbf368dc43ec8e28911044ecef6a0", "h_q3_r3"),
                    5: ("ee6e9c151a68e5db91de2f72aa7a37b7a7b12f95a7f560e2e240b887b1b3425b", "h_q3_r2"),
                    6: ("ee6e9c151a68e5db91de2f72aa7a37b7a7b12f95a7f560e2e240b887b1b3425b", "h_q3_r2")}


@pytest.mark.parametrize("players", [3, 4, 5, 6])
def test_random_boards_shuffle_land_only_and_keep_their_pre_ring_layouts(players):
    shipped = SeafarersGame("base", players, seed=49)
    game = SeafarersGame("base", players, seed=49, board_seed=7)
    sea = lambda g: sorted((h.id, h.number, h.vertices) for h in g.board.hexes.values() if h.terrain is Terrain.SEA)
    assert sea(game) == sea(shipped) and sea(game)  # the ring exists and never moves
    land = [[h.id, h.terrain.name, h.number] for h in sorted(game.board.hexes.values(), key=lambda h: h.id)
            if h.terrain is not Terrain.SEA]
    assert (hashlib.sha256(json.dumps(land).encode()).hexdigest(), game.board.robber_hex) == PRE_RING_BOARD_7[players]
    box = gs.analyze_position(game, [])
    assert box["game"]["board"]["layout_hash"] == PRE_RING_BOARD_7[players][0]  # land-only, like the scripts


# ---------- competitiveness (VP spread) ----------

def _spread_row(final, after, winner, *, board=0, task="b0-d0-r0", turns=80, layout="L0"):
    """A minimal completed row: ``after`` maps a round to every seat's VP (or ``None`` for an unreached seat)."""
    seats = [{"seat": i, "outcome": {"vp": vp, "won": i == winner,
                                     "vp_after_round": {r: v[i] for r, v in after.items() if v[i] is not None}}}
             for i, vp in enumerate(final)]
    return {"task_id": task, "board_index": board, "outcome": "completed", "winner": winner, "turns": turns,
            "stats": {"status": "ok", "seats": seats,
                      "game": {"truncated": False, "board": {"layout_hash": layout}}}}


def test_game_spread_handles_leader_ties_and_games_that_end_early():
    import statistics
    row = _spread_row([10, 9, 6, 3], {"5": [2, 2, 2, 2], "10": [3, 4, 4, 2], "15": [6, 6, 5, 3]}, 0, turns=61)
    m = ex.game_spread(row)
    assert m["final_sd"] == pytest.approx(statistics.pstdev([10, 9, 6, 3]))
    assert (m["win_margin"], m["first_minus_last"], m["close_finish"], m["turns"]) == (1, 7, True, 61)
    assert m["sd_r10"] == pytest.approx(statistics.pstdev([3, 4, 4, 2]))
    assert m["leader_r10_wins"] is False  # seats 1 and 2 tied for the lead, the winner was behind
    assert m["leader_r15_wins"] is True  # tied with seat 1 for the lead: a tie counts for every tied seat
    assert m["sd_r20"] is None  # never reached round 20
    # One seat missing a round means the round was not reached; a two-point margin is not close.
    m = ex.game_spread(_spread_row([12, 10, 4], {"10": [5, 4, 3], "15": [7, None, 4]}, 0))
    assert m["sd_r15"] is None and m["leader_r15_wins"] is None and m["leader_r10_wins"] is True
    assert m["win_margin"] == 2 and m["close_finish"] is False


def test_competitiveness_skips_rows_without_an_ok_box_score_and_counts_round_games():
    rows = [_spread_row([10, 4, 4], {"10": [5, 2, 2], "20": [9, 4, 4]}, 0, board=0),
            _spread_row([10, 8, 8], {"10": [3, 4, 4]}, 0, board=1, task="b1-d0-r0"),
            {**_spread_row([10, 8, 8], {}, 0, board=1, task="b1-d1-r0"), "stats": {"status": "unsupported"}},
            {**_spread_row([9, 8, 8], {}, 0, board=1, task="b1-d2-r0"), "outcome": "truncated"}]
    section = ex._competitiveness(rows)
    section = ex._competitiveness(rows + [{**rows[0], "outcome": "error", "stats": None}])
    assert section["games"] == 2 and section["skipped"] == {"errored": 1, "no_ok_box_score": 1, "truncated": 1}
    metrics = section["metrics"]
    assert metrics["sd_r20"]["n"] == 1 and metrics["sd_r10"]["n"] == 2
    assert metrics["win_margin"]["mean"] == 4 and metrics["close_finish"]["mean"] == 0.0
    assert metrics["leader_r10_wins"]["mean"] == 0.5
    assert section["bootstrap"] == {"boards": 2, "draws": ex.BOOTSTRAP_DRAWS, "seed": ex.BOOTSTRAP_SEED}
    assert metrics["win_margin"]["board_bootstrap95"] == [2.0, 6.0]  # boards 0 (margin 6) and 1 (margin 2)


def test_compare_spread_pairs_by_task_and_refuses_different_layouts(parallel_run, tmp_path):
    directory, _ = parallel_run
    same = ex.compare_spread(directory, directory)
    assert same["paired_games"] == 6 and same["only_a"] == same["only_b"] == 0
    assert all(m["difference"] == 0 for m in same["metrics"].values() if m["n"])
    assert same["bootstrap"]["boards"] == 2 and "| final_sd | 6 |" in ex.format_compare_spread(same)
    fewer = tmp_path / "fewer"
    _tampered_copy(directory, fewer, lambda rows: rows.pop())
    assert ex.compare_spread(directory, fewer)["only_a"] == 1
    moved = tmp_path / "moved"

    def other_layout(rows):
        rows[0]["stats"]["game"]["board"]["layout_hash"] = "0" * 64

    _tampered_copy(directory, moved, other_layout)
    with pytest.raises(ex.ExperimentError, match="different board layouts"):
        ex.compare_spread(directory, moved)
    reseeded = tmp_path / "reseeded"

    def other_seed(rows):
        rows[1]["seed"] += 1

    _tampered_copy(directory, reseeded, other_seed)
    with pytest.raises(ex.ExperimentError, match="different game or board seeds"):
        ex.compare_spread(directory, reseeded)
    broken = tmp_path / "broken"

    def no_box_score(rows):
        rows[2]["stats"] = {"status": "unsupported"}

    _tampered_copy(directory, broken, no_box_score)
    assert ex.compare_spread(broken, broken)["skipped"] == {"a_no_ok_box_score+b_no_ok_box_score": 1}
    assert ex.main(["compare-spread", str(directory), str(directory), "--json", str(tmp_path / "c.json")]) == 0
    assert json.loads((tmp_path / "c.json").read_text())["paired_games"] == 6
