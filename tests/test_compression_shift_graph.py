"""scripts/compression/compression_shift_graph.py (state-compression R5): zero-initialised transfer of Base graph models
to other modes, bwr Builder-56 alignment, board-disjoint splits, recalibration and early stopping."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
torch = pytest.importorskip("torch")
import compression_baselines as cb  # noqa: E402
import compression_robustness_graph as cgr  # noqa: E402
import compression_shift_graph as sh  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402
from test_state_graph import MODES, _midgame  # noqa: E402


def _table(mode: str, n: int = 3, steps: int = 200) -> sg.GraphTable:
    env = _midgame(*MODES[mode], steps=steps)
    views = [env.observe(s)["view"] for s in range(min(n, MODES[mode][1]))]
    return sg.table_from_views(views)


def _stats(table: sg.GraphTable) -> dict:
    return {t: (np.zeros(len(sg.DENSE_FIELDS[t]), np.float32), np.ones(len(sg.DENSE_FIELDS[t]), np.float32))
            for t in sg.NODE_TYPES}


@pytest.fixture(scope="module")
def base_model():
    torch.manual_seed(0)
    base = _table("base")
    seen = sh.base_seen(base, np.arange(base.rows))
    model = cgr.make_variant(torch, base.topology, _stats(base), **cgr.GRAPH_SPECS["g_bneck2"][0])
    with torch.no_grad():  # random non-zero weights everywhere, so zeroing is what makes inputs inert
        for p in model.parameters():
            p.normal_(0, 0.3)
    return base, seen, model


def _transferred(base_model, mode):
    base, seen, model = base_model
    import copy
    m = copy.deepcopy(model)
    target = _table(mode)
    zeroed = sh.transfer(torch, m, target.topology, seen)
    return m, target, seen, zeroed


def _logits(model, dense):
    model.eval()
    with torch.no_grad():
        return model({t: torch.as_tensor(v) for t, v in dense.items()})[0].numpy()


@pytest.mark.parametrize("mode", ["ck", "seafarers", "combined"])
def test_transfer_zeroes_unseen_inputs_and_runs(base_model, mode):
    m, target, seen, zeroed = _transferred(base_model, mode)
    b = m.base
    for t in sg.NODE_TYPES:
        lin = b.num[t].linear if hasattr(b.num[t], "linear") else b.num[t]
        for j, ok in enumerate(seen["numeric"][t]):
            if not ok:
                assert torch.all(lin.weight[:, j] == 0), (t, sg.DENSE_FIELDS[t][j])
        for j, card in b.cat_cols[t]:
            c = sg.DENSE_FIELDS[t][j]
            for v in range(card):
                if v not in seen["categorical"][t][c]:
                    assert torch.all(b.emb[f"{t}_{j}"].weight[v] == 0), (t, c, v)
    # Base never saw a 4th player, knights, ships or sea hexes: these must be among the zeroed inputs
    assert 4 in zeroed["embedding_rows"]["vertex.owner"]
    assert "rel_r3" in zeroed["numeric_columns"]["player"]
    if mode != "ck":
        assert sg.TERRAIN_IDS["sea"] in zeroed["embedding_rows"]["hex.terrain"]
        assert 2 in zeroed["embedding_rows"]["edge.kind"]
    if mode != "seafarers":
        assert sg.VERTEX_KIND["KNIGHT"] in zeroed["embedding_rows"]["vertex.kind"]
    z = _logits(m, target.assemble(np.arange(target.rows)))
    assert z.shape == (target.rows,) and np.all(np.isfinite(z))
    assert m.base.ntype.shape[0] == target.topology.nodes


def test_unseen_inputs_cannot_move_the_zero_shot_output(base_model):
    m, target, seen, _ = _transferred(base_model, "combined")
    dense = target.assemble(np.arange(target.rows))
    z0 = _logits(m, dense)
    moved = {t: v.copy() for t, v in dense.items()}
    for t in sg.NODE_TYPES:  # every column Base saw constant: set to arbitrary values
        for j, ok in enumerate(seen["numeric"][t]):
            if not ok and sg.DENSE_FIELDS[t][j] not in sg.CATEGORICAL[t]:
                moved[t][..., j] = 7
    hf = sg.DENSE_FIELDS["hex"].index("terrain")
    terr = moved["hex"][..., hf]
    sea, gold = sg.TERRAIN_IDS["sea"], sg.TERRAIN_IDS["gold"]
    assert sea not in seen["categorical"]["hex"]["terrain"] and gold not in seen["categorical"]["hex"]["terrain"]
    moved["hex"][..., hf] = np.where(terr == sea, gold, np.where(terr == gold, sea, terr))  # unseen <-> unseen
    np.testing.assert_allclose(_logits(m, moved), z0, rtol=1e-5, atol=1e-5)
    # a seen input still moves it
    seen_col = sg.DENSE_FIELDS["player"].index("rel_r1")
    assert seen["numeric"]["player"][seen_col]
    moved["player"][:, 0, seen_col] += 3
    assert np.max(np.abs(_logits(m, moved) - z0)) > 1e-4


def test_finetune_stats_only_change_unseen_columns(base_model):
    base, seen, model = base_model
    import copy
    m = copy.deepcopy(model)
    target = _table("ck")
    before = {t: getattr(m.base, f"mean_{t}").clone() for t in sg.NODE_TYPES}
    stats = {t: (np.full(len(sg.DENSE_FIELDS[t]), 5.0, np.float32), np.full(len(sg.DENSE_FIELDS[t]), 2.0, np.float32))
             for t in sg.NODE_TYPES}
    sh.transfer(torch, m, target.topology, seen, stats)
    for t in sg.NODE_TYPES:
        mean = getattr(m.base, f"mean_{t}")
        for j, ok in enumerate(seen["numeric"][t]):
            assert float(mean[j]) == (float(before[t][j]) if ok else 5.0)
    with pytest.raises(AssertionError):
        sh.transfer(torch, m, target.topology, seen)


def _fake_b56(games, rows_per_game):
    keys, won, gid, feats = [], [], [], []
    for i, (task, n) in enumerate(zip(games, rows_per_game)):
        k = np.stack([np.arange(n) // 3, np.arange(n) % 3, np.arange(n) * 5, np.arange(n) % 3], 1).astype(np.int32)
        keys.append(k)
        won.append((k[:, 1] == 1).astype(np.float32))
        gid.append(np.full(n, i, np.int32))
        feats.append(np.arange(n * 56, dtype=np.float32).reshape(n, 56) + 1000 * i)
    return SimpleNamespace(keys=np.concatenate(keys), won=np.concatenate(won), game_id=np.concatenate(gid),
                           features=np.concatenate(feats), games=[{"task_id": t} for t in games])


def _result(task, n, sel):
    k = np.stack([np.arange(n) // 3, np.arange(n) % 3, np.arange(n) * 5, np.arange(n) % 3, np.zeros(n)], 1)
    return {"task_id": task, "keys": k.astype(np.int32), "won": (k[:, 1] == 1).astype(np.int8), "sel": np.asarray(sel)}


def test_bwr_builder56_join_aligns_by_key_and_label():
    b = _fake_b56(["b0", "b1"], [9, 6])
    out, checked = sh.join_b56([_result("b1", 6, [0, 5]), _result("b0", 9, [2])], b)
    assert checked == 15
    np.testing.assert_array_equal(out[0], b.features[9:15][[0, 5]])
    np.testing.assert_array_equal(out[1], b.features[[2]])
    bad = _result("b0", 9, [0])
    bad["keys"][4, 2] += 1                       # a step differs
    with pytest.raises(ValueError, match="align"):
        sh.join_b56([bad], b)
    bad = _result("b0", 9, [0])
    bad["won"][0] = 1 - bad["won"][0]            # a label differs
    with pytest.raises(ValueError, match="labels"):
        sh.join_b56([bad], b)
    with pytest.raises(ValueError, match="align"):
        sh.join_b56([_result("b0", 8, [0])], b)  # a row missing
    with pytest.raises(ValueError, match="no Builder-56"):
        sh.join_b56([_result("b9", 9, [0])], b)


def test_splits_are_board_disjoint_and_curves_use_train_games_only():
    board = np.arange(800)
    split = sh.split_of_board(board)
    assert set(board[split == 1] % 10) == {8} and set(board[split == 2] % 10) == {9}
    assert (split == 0).sum() == 640 and (split == 1).sum() == 80 and (split == 2).sum() == 80
    ms = {"train_games": np.flatnonzero(split == 0)}
    for n in sh.R5B_NS:
        for seed in (0, 1):
            g = sh.curve_games(ms, n, seed)
            assert len(g) == min(n, 640) and len(set(g)) == len(g)
            assert np.all(split[g] == 0)
            np.testing.assert_array_equal(g, sh.curve_games(ms, n, seed))      # deterministic
    assert not np.array_equal(sh.curve_games(ms, 100, 0), sh.curve_games(ms, 100, 1))
    np.testing.assert_array_equal(sh.select_rows(50, 24, "b3-d0-r0"), sh.select_rows(50, 24, "b3-d0-r0"))
    assert len(sh.select_rows(10, 24, "x")) == 10


def test_stored_smoke_corpora_if_present():
    root = ROOT.parent / "r5" / "smoke" / "data"
    if not (root / "ck" / "store.npz").exists():
        pytest.skip("no smoke stores")
    for mode in ("ck", "seafarers", "combined"):
        c = sh.Corpus(root / mode)
        boards = {s: set(c.board[c.games_of(s)]) for s in sh.SPLITS}
        assert not (boards["train"] & boards["val"]) and not (boards["train"] & boards["test"])
        rows = c.subsample("test", 5, 1)
        assert np.all(c.split_game[c.row_game[rows]] == 2)
        assert np.array_equal(c.keys[:, 4], c.board[c.row_game])


def test_fit_intercept_recovers_shift():
    rng = np.random.default_rng(0)
    z = rng.normal(size=20000)
    y = (rng.random(20000) < cb.sigmoid(z - 1.0)).astype(float)
    assert abs(sh.fit_intercept(z, y, np.ones_like(z)) + 1.0) < 0.05


def test_patient_trainer_stops_early_and_keeps_best():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    x = torch.zeros(64, 1)
    y = torch.from_numpy((np.arange(64) % 2).astype(np.float32))
    calls = []

    def predict_val():
        calls.append(1)
        return np.full(4, 0.5)  # never improves after the first check

    split = cb.Split(np.zeros((4, 0)), np.array([0, 1, 0, 1.0]), np.arange(4), np.zeros(4), np.zeros(4))
    info = sh.train_patient(model, lambda idx, rng: (model(x[idx]).squeeze(-1), y[torch.from_numpy(idx)]), 64,
                            predict_val, split, steps=1000, lr=1e-2, batch=8, seed=0, eval_every=10,
                            weights=np.ones(64), log=lambda m: None, patience=3)
    assert info["early_stopped"] and info["best_step"] == 10 and info["steps"] == 40 and len(calls) == 4


def test_clean_makes_json_safe():
    import json
    out = sh.clean({"a": np.float64("nan"), "b": [np.int64(3), float("inf")], "c": np.arange(2)})
    assert json.dumps(out, allow_nan=False) == '{"a": null, "b": [3, null], "c": [0, 1]}'
