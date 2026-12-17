from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
import compression_baselines as cb  # noqa: E402


def _split(rng, games, rows_per_game=30, features=6, board_offset=0):
    """Synthetic: feature 0 drives the label early, feature 1 late; the rest are noise."""
    g = np.repeat(np.arange(games), rows_per_game)
    rounds = np.tile(np.arange(rows_per_game), games)
    X = rng.normal(size=(len(g), features))
    late = rounds >= rows_per_game // 2
    z = np.where(late, 2.5 * X[:, 1], 2.5 * X[:, 0]) - 0.7
    y = (rng.random(len(g)) < cb.sigmoid(z)).astype(np.float64)
    board = board_offset + np.arange(games) // 3
    return cb.Split(X, y, g, rounds, board)


def test_fit_logistic_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    y = (rng.random(20000) < cb.sigmoid(0.5 + 1.5 * X[:, 0] - 1.0 * X[:, 1])).astype(float)
    beta = cb.fit_logistic(cb.design(X, [0, 1]), y, np.ones(20000), lam=0.0)
    assert np.allclose(beta, [0.5, 1.5, -1.0], atol=0.08)


def test_game_loss_weights_games_equally():
    split = cb.Split(np.zeros((3, 1)), np.array([1.0, 1.0, 1.0]), np.array([0, 0, 1]), np.zeros(3, int),
                     np.array([0, 1]))
    p = np.array([0.5, 0.5, 1.0])
    assert cb.game_loss(p, split) == pytest.approx(np.log(2) / 2, abs=1e-6)
    assert np.allclose(cb.game_weights(split.g, 2), [0.75, 0.75, 1.5])


def test_board_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(1)
    diff = rng.normal(-0.01, 0.02, size=300)
    board = np.arange(300) // 3
    out = cb.board_bootstrap(diff, board, draws=500, seed=0)
    assert out["lo"] < out["mean"] < out["hi"] and out["boards"] == 100


def test_stage_cutpoints_terciles():
    c1, c2 = cb.stage_cutpoints(np.tile(np.arange(30), 10))
    assert (c1, c2) == (10, 20)


def test_forward_select_and_pls():
    rng = np.random.default_rng(2)
    train, val = _split(rng, 60), _split(rng, 20, board_offset=100)
    sel = cb.forward_select(train, val, 2, lam=1e-4)
    assert set(sel["order"]) == {0, 1}
    late = train.rounds >= 15
    sub = cb.forward_select(train.subset(late), val.subset(val.rounds >= 15), 1, lam=1e-4)
    assert sub["order"] == [1]
    rots = cb.pls_rotations(train.X, train.y, cb.game_weights(train.g, train.games), 3)
    assert [r.shape for r in rots] == [(6, 1), (6, 2), (6, 3)]


def test_run_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    splits = {"train": _split(rng, 60), "val": _split(rng, 21, board_offset=100),
              "test": _split(rng, 21, board_offset=200)}
    names = ["vp", "vp_margin", "a", "b", "c", "d"]
    info = cb.run(splits, names, ks=(1, 2), kmax=2, dims=(1, 2), clusters=2, leaf_grid=(7,), hgb_iters=20,
                  hgb_every=10, draws=50, log=lambda _: None)
    info["data"] = {"split_rule": "synthetic"}
    m = info["metrics"]
    assert m["static_k2"]["test"] < m["constant"]["test"]
    # the stage-specific single feature beats one global feature with per-stage coefficients
    assert m["stage_subset_k1"]["test"] < m["stage_shared_k1"]["test"]
    assert info["contexts"]["stage"]["subsets"]["early"]["order"][0] == "vp"
    assert "stage_subset_k2 - stage_shared_k2" in info["paired"]
    cb.write_report(info, tmp_path)
    assert "Paired test differences" in (tmp_path / "REPORT.md").read_text()


def test_run_rejects_kmax_below_budget():
    rng = np.random.default_rng(4)
    splits = {"train": _split(rng, 6), "val": _split(rng, 3), "test": _split(rng, 3)}
    with pytest.raises(ValueError):
        cb.run(splits, ["vp", "vp_margin", "a", "b", "c", "d"], ks=(4, 8), kmax=4, log=lambda _: None)
