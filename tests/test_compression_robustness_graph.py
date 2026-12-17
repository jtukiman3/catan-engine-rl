"""scripts/compression/compression_robustness_graph.py (state-compression R part 2): graph variants (bottleneck,
depth, Builder-56 injection), arm registration through part 1's hook, and matched flat reruns."""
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
import compression_graph as cg  # noqa: E402
import compression_robustness as rb  # noqa: E402
import compression_robustness_graph as rg  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402
from catan_engine.rl import RandomPolicy  # noqa: E402
from test_state_graph import MODES, _midgame  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    env = _midgame(*MODES["base"], steps=150)
    views, labels, game = [], [], []
    policies = [RandomPolicy(i, favor_building=True) for i in range(3)]
    for step in range(80):
        if env.actor is None:
            break
        if step % 10 == 0:
            for s in range(3):
                views.append(env.observe(s)["view"])
                labels.append(float(s == 0))
                game.append(step // 40)
        env.step(env.actor, policies[env.actor].choose_action(env.observe(env.actor)))
    top = sg.Topology.from_view(views[0])
    table = sg.GraphTable.from_graphs([sg.encode_graph(v, top) for v in views])
    rows = np.arange(len(views))
    b56 = np.random.default_rng(0).normal(size=(len(views), 56)).astype(np.float32)
    return SimpleNamespace(top=top, table=table, rows=rows, y=np.asarray(labels), g=np.asarray(game), b56=b56,
                           stats=cg.norm_stats(table, rows))


def test_plain_variant_equals_g1(tiny):
    torch.manual_seed(1)
    v = rg.make_variant(torch, tiny.top, tiny.stats)
    dense = tiny.table.assemble(tiny.rows[:5])
    with torch.no_grad():
        a, att_a = v(dense)
        b, att_b = v.base(dense)
    assert torch.allclose(a, b) and torch.allclose(att_a, att_b)
    assert len(v.base.layers) == cg.CONFIG["layers"] == 3


@pytest.mark.parametrize("d", [2, 8])
def test_bottleneck_code_shape(tiny, d):
    v = rg.make_variant(torch, tiny.top, tiny.stats, bottleneck=d)
    dense = tiny.table.assemble(tiny.rows[:4])
    with torch.no_grad():
        code, _ = v.encode(dense)
        logit, _ = v(dense)
    assert code.shape == (4, d) and logit.shape == (4,)
    assert v.base.head[0].in_features == d
    # the head after the code is nonlinear, so d is a real bandwidth limit (not one linear direction)
    assert any(isinstance(m, torch.nn.GELU) for m in v.base.head)


def test_depth_one(tiny):
    v = rg.make_variant(torch, tiny.top, tiny.stats, layers=1)
    assert len(v.base.layers) == 1
    with torch.no_grad():
        assert v(tiny.table.assemble(tiny.rows[:3]))[0].shape == (3,)


def test_b56_injection_reaches_the_output(tiny):
    torch.manual_seed(2)
    v = rg.make_variant(torch, tiny.top, tiny.stats, b56=True)
    dense = tiny.table.assemble(tiny.rows[:4])
    with pytest.raises(ValueError):
        v(dense)
    with torch.no_grad():
        a = v(dense, tiny.b56[:4])[0]
        b = v(dense, tiny.b56[:4] + 1.0)[0]
        # zero injection weights -> exactly the plain G1 forward
        v.inject.weight.zero_()
        v.inject.bias.zero_()
        c = v(dense, tiny.b56[:4])[0]
        d = v.base(dense)[0]
    assert not torch.allclose(a, b)
    assert torch.allclose(c, d, atol=1e-6)


def test_arms_registered_through_part1_hook():
    for name in rg.GRAPH_SPECS:
        assert name in rb.ARMS and rb.ARMS[name].source == "graph"
    for name in rg.FLAT_ARMS:
        assert rb.ARMS[name].source == "b56"
    for a, b in rg.PAIRS:
        assert a in rb.ARMS and b in rb.ARMS


def test_graph_arm_fit_and_score_tiny(tiny, monkeypatch):
    store = SimpleNamespace(table=tiny.table, topology=tiny.top)
    monkeypatch.setattr(rg.G, "store", store)
    monkeypatch.setattr(rg.G, "b56", tiny.b56)
    monkeypatch.setattr(rg.G, "stats", tiny.stats)
    monkeypatch.setattr(rg.G, "train_cfg", {"steps": 4, "batch": 4, "lr": 1e-3, "evals": 2})
    w = np.ones(len(tiny.y))
    w[:2] = 0  # zero-multiplicity rows are never sampled
    train = rb.FitData({"grow": tiny.rows}, tiny.y, w)
    val = rb.FitData({"grow": tiny.rows, "g": tiny.g}, tiny.y, cb.game_weights(tiny.g, tiny.g.max() + 1))
    fitted, info = rb.ARMS["g_b56_bneck2"].fit(train, val, {"seed": 0})
    assert info["steps"] == 4 and np.isfinite(info["val_loss"]) and info["params"] > 0
    z = fitted.logits({"grow": tiny.rows})
    # bank-style rows: own table, own Builder-56
    z2 = fitted.logits({"graph_idx": tiny.rows, "graph_table": tiny.table, "b56": tiny.b56})
    assert z.shape == (len(tiny.rows),) and np.allclose(z, z2, atol=1e-5)


def test_matched_flat_rerun_shares_games_and_multiplicities(monkeypatch):
    board_of_game = np.repeat(np.arange(40), 3)  # 40 boards x 3 games
    monkeypatch.setattr(rb.State, "bbb", {"board_train": board_of_game})
    monkeypatch.setattr(rg.G, "base_r3", rb.sample_games_by_board(board_of_game, 30, np.random.default_rng(0)))
    args = SimpleNamespace(arms="g_full,g_bneck2,pls_d2,logit_56", r1_ns="12,1000", resamples=2, boots=3)
    tasks = rg.make_tasks(args)
    units: dict = {}
    for t in tasks:
        units.setdefault((t["test"], t["key"], t["unit"]), []).append(t)
    assert len(units) == 2 + 1 + 3  # n=12 x 2, all x 1, 3 boots
    for key, ts in units.items():
        assert sorted(tuple(t["arms"]) for t in ts) == [("g_bneck2",), ("g_full",), ("pls_d2", "logit_56")]
        assert len({t["seed"] for t in ts}) == 1
        mults = [rg.game_multiplicity(t) for t in ts]
        for m in mults[1:]:
            assert np.array_equal(m, mults[0])
        if key[0] == "r3":
            m = mults[0]
            assert set(np.flatnonzero(m)) <= set(rg.G.base_r3.tolist())
            # a board bootstrap of the base subset: per board, all its games share one count
            for b in np.unique(board_of_game[rg.G.base_r3]):
                games = rg.G.base_r3[board_of_game[rg.G.base_r3] == b]
                assert len(set(m[games])) == 1
        elif key[1] == "12":
            assert mults[0].sum() == 12
    # distinct retrains differ
    r3 = [rg.game_multiplicity(units[("r3", "boot30", u)][0]) for u in range(3)]
    assert not np.array_equal(r3[0], r3[1])


def test_combined_verdicts_sum_tests():
    V = {"r1": {"a - b": {"better": 1, "worse": 0, "equal": 1, "mean_equal": 2, "mean_better": 0,
                          "mean_worse": 0, "conditions": 2}},
         "r3": {"a - b": {"better": 2, "worse": 0, "equal": 4, "mean_equal": 2, "mean_better": 0,
                          "mean_worse": 0, "conditions": 2}}}
    c = rg.combined_verdicts(V, [("a", "b")])["a - b"]
    assert c["better"] == 3 and c["equal"] == 5 and c["conditions"] == 4 and c["verdict"] == "supported"
