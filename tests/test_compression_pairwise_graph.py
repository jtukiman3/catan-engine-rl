"""scripts/compression/compression_pairwise_graph.py (state-compression G3): targets, loss, split, bank disjointness."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_pairwise_graph as pg  # noqa: E402
from catan_engine import decision_bank as db  # noqa: E402

torch = pytest.importorskip("torch")
GRAPH_MODELS = ROOT.parent / "g1" / "models"
M2B = ROOT.parent / "m2b-full"


def test_discordant_counts_use_the_same_continuation():
    won = np.array([[1, 1, 0, 0],
                    [1, 0, 1, 0],
                    [0, 0, 0, 0]])
    n = pg.discordant_counts(won)
    # a=0 vs b=1: j=1 (0 won, 1 lost) -> 1; b over a: j=2 -> 1. Concordant j=0, j=3 dropped.
    assert n[0, 1] == 1 and n[1, 0] == 1
    assert n[0, 2] == 2 and n[2, 0] == 0 and n[1, 2] == 2 and n[2, 1] == 0
    assert np.all(np.diag(n) == 0)
    # Same marginal win rates, different pairing: perfectly correlated -> no discordance.
    assert pg.discordant_counts(np.array([[1, 0], [1, 0]])).sum() == 0
    assert pg.discordant_counts(np.array([[1, 0], [0, 1]])).sum() == 2


def test_position_target_offered_only_and_per_continuation():
    position = {"meta": {"choice": [True, False, True]},
                "arrays": {"won": np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1]], np.int8)}}
    t = pg.position_target(position)
    assert t["candidates"].tolist() == [0, 2]
    assert np.allclose(t["counts"], np.array([[0, 2], [1, 0]]) / 4)


def test_bt_loss_matches_reference_and_optimum_is_the_paired_odds():
    counts = np.array([[0, 3, 1], [1, 0, 2], [0, 1, 0]], np.float64)
    s = np.array([0.3, -0.2, 0.5])
    t = torch.tensor(s, requires_grad=True)
    loss = pg.bt_loss(torch, t, torch.tensor(counts))
    assert np.isclose(float(loss.detach()), pg.bt_loss_np(s, counts))
    manual = -sum(counts[a, b] * np.log(1 / (1 + np.exp(-(s[a] - s[b])))) for a in range(3) for b in range(3))
    assert np.isclose(float(loss.detach()), manual)
    # Two options: the minimiser is s_a - s_b = log(N_ab / N_ba).
    two = torch.tensor([[0.0, 3.0], [1.0, 0.0]], dtype=torch.float64)
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([x], max_iter=200)

    def closure():
        opt.zero_grad()
        value = pg.bt_loss(torch, x, two)
        value.backward()
        return value
    opt.step(closure)
    assert np.isclose(float((x[0] - x[1]).detach()), np.log(3.0), atol=1e-5)
    # The gradient raises the option that wins the discordant pairs.
    z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    pg.bt_loss(torch, z, two).backward()
    assert z.grad[0] < 0 < z.grad[1]


def test_aggregate_is_logit_of_weighted_mean_probability():
    rows = torch.tensor([0.0, 2.0, -1.0, 1.0], dtype=torch.float64)  # cand 0: two draws; cand 1: one; cand 2: one
    cand = torch.tensor([0, 0, 1, 2])
    weight = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float64)
    p = pg.aggregate(torch, rows, cand, weight, 3, "prob")
    sig = lambda v: 1 / (1 + np.exp(-v))
    expected = np.array([0.5 * sig(0) + 0.5 * sig(2), sig(-1), sig(1)])
    assert np.allclose(p.numpy(), np.log(expected / (1 - expected)))
    lin = pg.aggregate(torch, rows, cand, weight, 3, "linear")
    assert np.allclose(lin.numpy(), [1.0, -1.0, 1.0])


def test_disjoint_check_and_split_by_board():
    pg.check_disjoint([920000, 920001], [900000, 900001])
    with pytest.raises(SystemExit, match="share 1 board"):
        pg.check_disjoint([920000, 900001], [900000, 900001])
    boards = np.repeat(np.arange(920000, 920020), 2)  # two positions per game
    train, val = pg.split_by_board(boards, 0.2, seed=3)
    assert sorted(np.r_[train, val].tolist()) == list(range(len(boards)))
    assert not set(boards[train]) & set(boards[val])
    assert len(set(boards[val])) == 4
    assert pg.split_by_board(boards, 0.2, seed=3)[1].tolist() == val.tolist()
    with_one = pg.split_by_board(np.array([5, 5]), 0.2)
    assert len(with_one[1]) == 0


def test_board_ci_resamples_boards():
    assert pg.board_ci(np.ones(6), [1, 1, 2, 2, 3, 3], 100) == [1.0, 1.0]
    assert pg.board_ci(np.ones(4), [7, 7, 7, 7], 100) is None
    lo, hi = pg.board_ci(np.array([0.0, 0.0, 1.0, 1.0]), [1, 1, 2, 2], 500)
    assert lo == 0.0 and hi == 1.0  # whole boards are drawn: means are 0, 0.5 or 1


def _bank(directory: Path, games: list[dict]) -> Path:
    for game in games:
        entry = game["positions"][0]
        db.save_position(db.build_position(entry, game["replay"], continuations=2, draws=2),
                         directory / "positions" / f"{entry['position_id']}.npz")
    (directory / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    return directory


@pytest.fixture(scope="module")
def banks(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3")
    evalb = _bank(root / "eval", [db.play_game(0)])
    train = _bank(root / "train", [db.play_game(i, 920000, 1920000) for i in range(2)])
    shared = root / "shared"
    shutil.copytree(evalb, shared)
    return {"eval": evalb, "train": train, "shared": shared, "root": root}


def test_main_refuses_banks_sharing_a_board(banks):
    with pytest.raises(SystemExit, match="share"):
        pg.main(["--train-bank", str(banks["shared"]), "--eval-bank", str(banks["eval"]), "--m2b", str(M2B),
                 "--out", str(banks["root"] / "out-refused")])
    with pytest.raises(SystemExit, match="same directory"):
        pg.main(["--train-bank", str(banks["eval"]), "--eval-bank", str(banks["eval"]), "--m2b", str(M2B),
                 "--out", str(banks["root"] / "out-same")])


@pytest.mark.skipif(not list(GRAPH_MODELS.glob("graph-s*.pt")) or not (M2B / "models" / "linear.json").exists(),
                    reason="G1 graph models / M2b linear models not available")
def test_end_to_end_tiny(banks):
    out = banks["root"] / "out"
    assert pg.main(["--train-bank", str(banks["train"]), "--eval-bank", str(banks["eval"]), "--m2b", str(M2B),
                    "--out", str(out), "--epochs", "1", "--rounds", "20", "--val-frac", "0.5"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["split"]["train_positions"] == 1 and report["split"]["val_positions"] == 1
    results = report["eval"]["results"]
    for arm in pg.ARMS:
        for name in ("g3_graph", "g3_lin56", "g2_graph", "pls_d2_56"):
            assert f"{name}|{arm}" in results
    assert len(list((out / "models").glob("g3-graph-*.pt"))) == 2 * len(list(GRAPH_MODELS.glob("graph-s*.pt")))
    assert (out / "REPORT.md").read_text().startswith("# State compression G3")
