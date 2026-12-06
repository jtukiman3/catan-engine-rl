"""catan_engine.measure.decouple: conditional logit, scales, Legendre basis, debiased shares, Shapley, KHB."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

import catan_engine.measure.decouple as D


def _run(pol, pos, win, policies, n, keys=None, feats=None, feat_names=(), factors=None, ck=False):
    G = len(win)
    keys = np.array([f"seed:{g // 2}" for g in range(G)] if keys is None else keys, dtype=object)
    F = np.zeros((G, n, len(feat_names))) if feats is None else feats
    run = D.RunData(Path("."), {"rules": {"players": n}}, "synthetic", n, ck, list(policies),
                    [f"t{g}" for g in range(G)], np.asarray(pol), np.asarray(pos), np.asarray(win), keys, F,
                    list(feat_names), np.full(G, 40), meta={"with_features": G if feats is not None else 0,
                                                             "_has_feats": np.ones(G, bool)})
    run.factors = factors
    return run


def _simulate(rng, G, n, theta, delta, C, cells_per_game=None):
    """Seats drawn at random from C policies; positions a random permutation; winner ~ softmax."""
    pol = rng.integers(0, C, size=(G, n))
    pos = np.array([rng.permutation(n) for _ in range(G)])
    eta = theta[pol] + delta[pos]
    p = np.exp(eta - eta.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    win = np.array([rng.choice(n, p=row) for row in p])
    return pol, pos, win


def test_legendre_orthonormal_and_signs():
    for n in (3, 4, 5, 6):
        p1, p2 = D.legendre(n)
        assert abs(p1.sum()) < 1e-12 and abs(p2.sum()) < 1e-12
        assert abs(np.linalg.norm(p1) - 1) < 1e-12 and abs(np.linalg.norm(p2) - 1) < 1e-12
        assert abs(p1 @ p2) < 1e-12
        assert np.all(np.diff(p1) > 0)
        assert p2[0] > 0 and p2[-1] > 0 and p2[n // 2] < 0
    p1, _ = D.legendre(2)
    assert np.allclose(p1, [-1 / math.sqrt(2), 1 / math.sqrt(2)])


def test_scales():
    s = D.scales(0.0, 4)
    assert s["ame_sym"] == pytest.approx(0) and s["rel_excess"] == pytest.approx(0) and s["elo"] == 0
    d = math.log(3)
    s = D.scales(d, 4)  # e^d = 3: p = 3 / 6
    assert s["ame_sym"] == pytest.approx(0.5 - 0.25)
    assert s["rel_excess"] == pytest.approx(1.0)
    assert s["elo"] == pytest.approx(400 * math.log10(3))


def test_clogit_recovers_parameters_and_pseudo_outcomes():
    rng = np.random.default_rng(1)
    theta = np.array([0.0, 0.5, -0.4])
    delta = np.array([0.0, 0.1, -0.1, 0.25])
    pol, pos, win = _simulate(rng, 12000, 4, theta, delta, 3)
    run = _run(pol, pos, win, ["a", "b", "c"], 4)
    X, _, _ = D.main_design(run)
    b, H, conv = D.clogit(X, run.Y())
    assert conv
    th, de = D.unpack(b, 3, 4)
    assert np.allclose(th, theta - theta.mean(), atol=0.06)
    assert np.allclose(de, delta - delta.mean(), atol=0.06)
    # zero-sum noise added to the outcomes leaves the estimate unbiased (pseudo-outcomes)
    noise = rng.normal(0, 0.2, size=(len(win), 4))
    noise -= noise.mean(1, keepdims=True)
    b2, _, _ = D.clogit(X, run.Y() + noise)
    assert np.allclose(b2, b, atol=0.08)


def test_factor_projections_decompose_theta():
    levels = [(s, p) for s in ("g", "t", "l") for p in ("x", "y")]
    A, S, P = D.factor_projections(levels)
    theta = np.random.default_rng(0).normal(size=6)
    total = A["S"] @ theta + A["P"] @ theta + A["SxP"] @ theta
    assert np.allclose(total, theta - theta.mean())
    for a, b in itertools.combinations(A.values(), 2):
        assert np.allclose(a.T @ b, 0, atol=1e-12)
    assert D.factor_projections(levels[:-1]) is None


def test_debiased_interaction_share_is_unbiased_under_null():
    """True gamma(S,P) = 0: the raw SxP variance is positive on average, the debiased one has median 0."""
    rng = np.random.default_rng(7)
    levels = [(s, p) for s in ("g", "l") for p in ("x", "y", "z")]
    A, _, _ = D.factor_projections(levels)
    alpha = {"g": -0.15, "l": 0.15}
    beta = {"x": 0.2, "y": 0.0, "z": -0.2}
    theta = np.array([alpha[s] + beta[p] for s, p in levels])
    raw, deb = [], []
    for rep in range(24):
        pol, pos, win = _simulate(rng, 900, 4, theta, np.zeros(4), 6)
        run = _run(pol, pos, win, [f"c{c}" for c in range(6)], 4,
                   keys=[f"seed:{rep}:{g // 3}" for g in range(900)])
        space = D.Keyspace(run.keys, rep)
        X, _, _ = D.main_design(run)
        b, _, _ = D.clogit(X, run.Y())

        def fit(w, b0):
            bb, _, _ = D.clogit(X, run.Y(), w, b0, max_iter=6)
            return {"theta": D.unpack(bb, 6, 4)[0]}

        boot = D.bootstrap(fit, space.ids(run.keys), space, 60, b)
        th = D.unpack(b, 6, 4)[0]
        Q = A["SxP"].T @ A["SxP"] / 6
        r, d = D.debiased_quadratic(th, np.cov(boot["theta"].T), Q)
        raw.append(r)
        deb.append(d)
    assert min(raw) > 0
    assert np.median(deb) == pytest.approx(0, abs=1e-3)
    assert np.mean(deb) < 0.5 * np.mean(raw)


def test_shapley_efficiency_and_position_attribution():
    rng = np.random.default_rng(3)
    pol, pos, win = _simulate(rng, 3000, 4, np.array([0.0, 0.6]), np.array([0.3, 0, 0, -0.3]), 2)
    run = _run(pol, pos, win, ["a", "b"], 4)
    sh = D.shapley_oof(run)
    assert set(sh["groups"]) == {"position", "policy"}
    assert sum(sh["nats_per_game"].values()) == pytest.approx(sh["full_gain_nats_per_game"])
    assert sh["nats_per_game"]["policy"] > sh["nats_per_game"]["position"] > 0


def test_opponent_confounding_flags_cyclic_windows():
    from catan_engine import experiments as ex
    pool = list(range(6))
    cyc = [[(r + k) % 6 for k in range(4)] for b in range(30) for r in range(6)]
    bal = []
    for b in range(60):
        t = ex.balanced_table(6, 4, b)
        bal += [[t[(r + k) % 4] for k in range(4)] for r in range(4)]
    for seats, flag in ((cyc, True), (bal, False)):
        G = len(seats)
        run = _run(np.array(seats), np.tile(np.arange(4), (G, 1)), np.zeros(G, int), [str(p) for p in pool], 4)
        assert D.opponent_confounding(run)["confounded"] is flag


def test_khb_recovers_mediated_position_effect():
    """Position effect fully carried by a pips feature: the direct effect is ~0, the share ~1."""
    rng = np.random.default_rng(11)
    G, n = 4000, 4
    pos = np.array([rng.permutation(n) for _ in range(G)])
    pips = 10 + 1.5 * (n - 1 - pos) + rng.normal(0, 1, size=(G, n))   # first pickers get better spots
    eta = 0.25 * pips
    p = np.exp(eta - eta.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    win = np.array([rng.choice(n, p=row) for row in p])
    names = ["total_pips"]
    run = _run(np.zeros((G, n), int), pos, win, ["a"], n, feats=pips[:, :, None], feat_names=names)
    space = D.Keyspace(run.keys, 1)
    out = D.khb(run, space, draws=30)
    blk = out["sets"]["total_pips"]["beta_lin"]
    assert blk["total"]["point"] < -0.3
    assert abs(blk["direct"]["point"]) < 0.1
    assert blk["share"] == pytest.approx(1.0, abs=0.25)


def test_placement_features_ck_split():
    stats = {"game": {"placements": [
        {"seat": 0, "pick": 1, "pips": 12, "hexes": [{"terrain": "FIELDS", "pips": 5}, {"terrain": "HILLS", "pips": 4},
                                                     {"terrain": "FOREST", "pips": 3}]},
        {"seat": 1, "pick": 2, "pips": 9, "hexes": []},
        {"seat": 0, "pick": 4, "pips": 7, "hexes": [{"terrain": "MOUNTAINS", "pips": 5}, {"terrain": "SEA", "pips": 0},
                                                    {"terrain": "PASTURE", "pips": 2}]}]}}
    f = D._placement_features(stats, 0, 2, True)
    assert f["settlement_pips"] == 12 and f["city_pips"] == 7
    assert f["settlement_pips_grain"] == 5 and f["city_pips_ore"] == 5 and f["city_pips_wool"] == 2
    g = D._placement_features(stats, 0, 2, False)
    assert g["first_pips"] == 12 and g["second_pips"] == 7


@pytest.fixture(scope="module")
def paired_runs(tmp_path_factory):
    from catan_engine import experiments as ex
    root = tmp_path_factory.mktemp("decouple")
    out = []
    for players in (3, 4):
        spec = {"name": f"dc-{players}p", "question": "q", "primary_metric": "win_rate",
                "rules": {"scenario": "base", "players": players, "max_steps": 4000},
                "boards": {"mode": "random", "count": 6, "seed": 99},
                "lineup": (["catan_engine.builder_params:port_route_tuned", "catan_engine.builder:builder_factory"]
                           * 2)[:players],
                "record": {"replays": True, "decision_timing": False}}
        ex.run(spec, root / f"{players}p", workers=2)
        out.append(root / f"{players}p")
    return out


def test_decouple_end_to_end_paired_and_luck(paired_runs, tmp_path):
    res = D.decouple(paired_runs, out=tmp_path / "dc", draws=40, khb_draws=10, luck=True, cache=tmp_path / "cache",
                     workers=1)
    assert (tmp_path / "dc" / "DECOUPLE.md").exists() and (tmp_path / "dc" / "decouple.json").exists()
    r3, r4 = res["runs"]
    assert r3["players"] == 3 and r4["players"] == 4
    assert r4["games"] > 0 and "khb" in r4 and "luck" in r4
    assert r4["luck"]["games"] > 0
    # the two runs share board seeds: one paired contrast
    (c,) = res["contrasts"]
    assert c["paired"] and c["board_overlap"] == pytest.approx(1.0)
    assert "beta_lin" in c and "rms_debiased_elo" in c
    md = (tmp_path / "dc" / "DECOUPLE.md").read_text()
    assert "Seat (pick-position) effects" in md and "Cross-run contrasts" in md


def test_cli(paired_runs, tmp_path):
    from catan_engine.measure.__main__ import main
    assert main(["decouple", str(paired_runs[1]), "--draws", "20", "--khb-draws", "5", "--out",
                 str(tmp_path / "cli"), "--no-cache"]) == 0
    assert (tmp_path / "cli" / "DECOUPLE.md").exists()
