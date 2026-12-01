"""catan_engine.compression: extraction alignment, groups, drop-group, stability, NaN-safe report, spec hook."""
import json
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from catan_engine import experiments as ex
from catan_engine import sequence_rows as sr
from catan_engine import state_tokens as st
from catan_engine.compression import analyze, compare
from catan_engine.compression import extract as cx
from catan_engine.compression import fit as F
from catan_engine.compression import interpret as ci
from catan_engine.compression import report as cr
from catan_engine.compression.groups import B56_GROUPS, GROUPS, group_of, groups_for, pool
from catan_engine.headless import make_env


@pytest.fixture(scope="module", autouse=True)
def experiments_home(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("home")
        patch.setenv(ex.HOME_ENV, str(home))
        patch.delenv(ex.INDEX_ENV, raising=False)
        yield home


def spec(**overrides):
    base = {"name": "tiny", "question": "Does the compression module run?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "max_steps": 5000, "domestic_trade": False},
            "boards": {"mode": "random", "count": 4, "seed": 11},
            "lineup": ["weighted", "weighted", "random"], "record": {"replays": True, "decision_timing": False}}
    return {**base, **overrides}


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("runs") / "tiny"
    ex.run(spec(), directory, workers=2)
    return directory


# ---------- extraction

def test_extraction_aligns_with_sequence_rows_and_labels(tiny_run):
    corpus = cx.extract(tiny_run, rows_per_game=60, cache=False, workers=2)
    rows = {r["task_id"]: r for r in ex._read_rows(tiny_run)}
    assert corpus.meta["dropped"] == [] and len(corpus.games) == len(rows) == 12
    assert corpus.X.dtype == np.float32 and corpus.b56.dtype == np.float32
    assert corpus.X.shape == (len(corpus.won), len(corpus.names)) and corpus.b56.shape[1] == 56
    vp = corpus.names.index("hand.true_vp")
    import gzip
    for g, game in enumerate(corpus.games[:3]):
        replay = json.loads(gzip.decompress((tiny_run / rows[game["task_id"]]["replay_file"]).read_bytes()))
        reference = sr.walk_replay(replay, expected_fingerprint=replay["fingerprint"])
        index = {(int(t), int(s)): i for i, (t, s) in enumerate(reference.keys[:, :2])}
        mine = np.flatnonzero(corpus.game == g)
        assert len(mine) == 60 // 3 * 3 or len(mine) == 3 * (game["turns"] + 1)
        for i in mine:
            j = index[(int(corpus.turn[i]), int(corpus.seat[i]))]
            # Builder-56 rows equal sequence_rows' rows at the same turn start and seat
            assert np.array_equal(corpus.b56[i], reference.features[j])
            # labels: true VP now, the win, final VP
            assert corpus.true_vp[i] == reference.true_vp[j, corpus.seat[i]] == corpus.X[i, vp]
            assert corpus.won[i] == float(corpus.seat[i] == game["winner"])
            assert corpus.final_vp[i] == reference.final_vp[corpus.seat[i]]
            later = index.get((int(corpus.turn[i]) + 5 * 3, int(corpus.seat[i])))
            if later is None:
                assert math.isnan(corpus.vp_gain5[i])
            else:
                assert corpus.vp_gain5[i] == reference.true_vp[later, corpus.seat[i]] - reference.true_vp[j, corpus.seat[i]]


def test_sampling_covers_the_game_and_respects_the_row_budget():
    turns = cx.sample_turns(100, 3, 24, 7, "b0-d0-r0")
    assert len(turns) == 8 and turns == sorted(set(turns)) and 0 <= turns[0] < 13 and turns[-1] > 87
    assert cx.sample_turns(100, 3, 24, 7, "b0-d0-r0") == turns
    assert cx.sample_turns(100, 3, 24, 8, "b0-d0-r0") != turns
    assert cx.sample_turns(2, 4, 24, 7, "x") == [0, 1, 2]


def test_cache_makes_a_second_extraction_a_hit_and_detects_tampering(tiny_run, tmp_path):
    first = cx.extract(tiny_run, rows_per_game=12, cache=tmp_path, workers=2)
    second = cx.extract(tiny_run, rows_per_game=12, cache=tmp_path, workers=2)
    assert first.meta["cache"]["hit"] is False and second.meta["cache"]["hit"] is True
    assert np.array_equal(first.X, second.X) and first.games == second.games
    assert cx.extract(tiny_run, rows_per_game=15, cache=tmp_path).meta["cache"]["hit"] is False


# ---------- groups

@pytest.mark.parametrize("scenario,players,ck", [("base", 3, False), ("base", 4, True), ("new-shores", 4, False),
                                                 ("fog-islands", 4, True)])
def test_every_field_is_in_exactly_one_group(scenario, players, ck):
    env = make_env(scenario, players, cities_knights=ck, backend="python")
    env.reset(seed=3)
    names = st.Layout.from_view(env.observe(0)["view"]).flat_names
    groups = groups_for(names, "flat")
    assert set(groups) <= set(GROUPS)
    columns = sorted(j for cols in groups.values() for j in cols)
    assert columns == list(range(len(names)))  # a partition: every field once
    assert group_of("hand.true_vp") == "own player" and group_of("player.r1.public_vp") == "opponents"
    assert group_of("player.r2.roads") == "routes" and group_of("global.barbarian_distance") == "mode-specific"
    pooled_X, pooled = pool(np.zeros((2, len(names)), dtype=np.float32), names)
    assert pooled_X.shape == (2, len(pooled)) and sorted(j for c in groups_for(pooled, "pooled").values()
                                                         for j in c) == list(range(len(pooled)))
    if ck:
        assert groups["mode-specific"]


def test_builder56_groups_cover_every_feature_once():
    named = [n for names in B56_GROUPS.values() for n in names]
    assert sorted(named) == sorted(sr.SNAPSHOT_FEATURES) and len(named) == 56


# ---------- drop-group, stability, NaN safety on synthetic data

def synthetic(n_games=240, rows=8, seed=0):
    """Own-player fields decide the win; hex fields are pure noise; boards cluster games."""
    rng = np.random.default_rng(seed)
    names = ["hand.res_ore", "player.r0.public_vp", "player.r0.cities"] + [f"hex.h{i}.pips" for i in range(6)]
    n = n_games * rows
    X = rng.normal(size=(n, len(names))).astype(np.float32)
    game = np.repeat(np.arange(n_games), rows)
    logit = 2.0 * X[:, 1] + 1.0 * X[:, 0]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.float32)
    rounds = np.tile(np.arange(rows), n_games) * 3
    board = np.arange(n_games) // 3
    return X, names, y, game, rounds, board


def test_drop_group_finds_the_informative_group_and_not_the_noise():
    X, names, y, game, rounds, board = synthetic()
    result = ci.analyse(X, names, y, game, rounds, board, feature_set="flat", own_vp="player.r0.public_vp",
                        seed=1, boots=6, draws=300)
    groups = {g["group"]: g for g in result["groups"]}
    assert set(groups) == {"own player", "hexes"}
    assert groups["own player"]["unique"] > 0.8 and groups["own player"]["stable"]
    assert groups["own player"]["loss_increase"]["lo"] > 0
    assert abs(groups["hexes"]["unique"]) < 0.05 and groups["hexes"]["alone"] < 0.05
    assert result["curve"]["k"][0]["field"] == "player.r0.public_vp"
    assert result["stability"]["stable"][:2] == ["player.r0.public_vp", "hand.res_ore"]
    assert result["models"]["top_k2"]["recovery"] > 0.95


def test_stability_scores_count_resamples_and_rank_intervals():
    names = ["a", "b", "c", "d"]
    boots = [[0, 1], [0, 2], [0, 1], [1, 0], [0, 2]]
    out = ci._stability([0, 1], boots, 2, names)
    share = {c["field"]: c["share"] for c in out["claims"]}
    assert share == {"a": 1.0, "b": 0.6}
    assert out["stable"] == ["a"] and out["unstable"] == ["b"]
    b = next(c for c in out["claims"] if c["field"] == "b")
    assert b["rank_lo"] == 1 and b["rank_hi"] == 3  # 3 = not in the top 2
    assert [(c["field"], c["share"]) for c in out["alternatives"]] == [("c", 0.4)]


def test_cross_fit_scores_every_game_once_and_folds_never_share_a_board():
    X, names, y, game, rounds, board = synthetic(n_games=60)
    data = F.make_data(X, names, y, game, rounds, board, seed=3)
    assert data.folds == 5 and data.X.dtype == np.float32
    seen = []
    for f in range(data.folds):
        a, b = data.fold_games[f]
        seen += list(range(a, b))
        assert not set(data.board[a:b]) & set(np.delete(data.board, np.arange(a, b)))
        w, val, test = data.splits(f)
        ta, tb = data.fold_rows[f]
        assert np.all(w[ta:tb] == 0) and test.X.shape[0] == tb - ta
    assert seen == list(range(len(data.board)))


def test_report_json_is_nan_safe(tmp_path):
    value = {"a": float("nan"), "b": [np.float32("inf"), np.int64(3)], "c": np.array([1.0, np.nan]), "_hidden": 1}
    cr.write_json(tmp_path / "x.json", value)
    loaded = json.loads((tmp_path / "x.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    assert loaded == {"a": None, "b": [None, 3], "c": [1.0, None]}


# ---------- end to end on the tiny run

def test_analyze_and_compare_write_reports(tiny_run, tmp_path):
    result = analyze(tiny_run, out=tmp_path / "a", rows_per_game=12, boots=3, cache=False, workers=2)
    text = (tmp_path / "a" / "COMPRESSION.md").read_text()
    assert text.index("## In plain language") < text.index("### Models")
    assert "most informative fields recover" in text and "Stable claims" in text
    loaded = json.loads((tmp_path / "a" / "compression.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    assert set(loaded["feature_sets"]) == {"b56", "pooled", "flat"} == set(result["feature_sets"])
    assert loaded["extraction"]["games"] == 12
    out = compare(tiny_run, tiny_run, out=tmp_path / "c", rows_per_game=12, cache=False, workers=2,
                  policy_a="weighted", policy_b="random", boots=5)
    assert (tmp_path / "c" / "COMPARE.md").exists() and set(out["feature_sets"]) == {"b56", "pooled"}
    assert out["a"]["rows"] == 2 * out["b"]["rows"]


# ---------- the experiments spec hook

def test_spec_hook_is_validated_and_leaves_identity_and_policy_hashes_unchanged():
    assert ex.validate(spec(analysis={"compression": {"boots": 5, "sets": ["pooled"]}})) == []
    assert ex.validate(spec(analysis={"compression": True})) == []
    errors = ex.validate(spec(analysis={"compression": {"boots": 0, "colour": 1, "sets": ["x"]}, "other": {}}))
    for expected in ("unknown analysis key 'other'", "unknown analysis.compression key 'colour'",
                     "analysis.compression.boots must be a positive integer", "analysis.compression.sets"):
        assert any(expected in e for e in errors), (expected, errors)
    plain = ex.resolve(spec())
    hooked = ex.resolve(spec(analysis={"compression": {"boots": 5}}))
    assert hooked["identity"] == plain["identity"]
    assert {n: p["policy_hash"] for n, p in hooked["code"]["policies"].items()} == {
        n: p["policy_hash"] for n, p in plain["code"]["policies"].items()}
    assert "analysis" not in hooked


def test_spec_hook_runs_the_analysis_after_the_report(tmp_path):
    hooked = spec(name="hooked", boards={"mode": "random", "count": 3, "seed": 5},
                  analysis={"compression": {"boots": 2, "rows_per_game": 6, "sets": ["pooled"]}})
    result = ex.run(hooked, tmp_path / "hooked", workers=2)
    assert (tmp_path / "hooked" / "report.md").exists() and (tmp_path / "hooked" / "COMPRESSION.md").exists()
    assert set(result["analyses"]["compression"]["feature_sets"]) == {"pooled"}
    assert ex.run(spec(name="plain", boards={"mode": "random", "count": 3, "seed": 5}), tmp_path / "plain",
                  workers=2)["analyses"] == {}
    assert not (tmp_path / "plain" / "COMPRESSION.md").exists()


def test_review_fixes_replays_required_unavailable_sets_and_cache_tracks_replay_bytes(tiny_run, tmp_path):
    errors = ex.validate(spec(analysis={"compression": {}}, record={"replays": False}))
    assert any("analysis.compression needs record.replays" in e for e in errors)
    with pytest.raises(ValueError, match="not available"):
        analyze(tiny_run, out=tmp_path / "x", sets=["b56", "nonsense"], rows_per_game=6, cache=False, boots=1)
    spec_json = json.loads((tiny_run / "spec.json").read_text())
    rows = sorted(ex._read_rows(tiny_run), key=lambda r: r["task_id"])
    key = cx.cache_key(spec_json, rows, rows_per_game=12, max_games=None, seed=1, directory=tiny_run)
    copy = tmp_path / "copy"
    import shutil
    shutil.copytree(tiny_run, copy)
    replay = copy / rows[0]["replay_file"]
    replay.write_bytes(replay.read_bytes() + b"\0")
    assert cx.cache_key(spec_json, rows, rows_per_game=12, max_games=None, seed=1, directory=copy) != key
