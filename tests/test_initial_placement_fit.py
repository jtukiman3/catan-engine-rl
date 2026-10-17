import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from catan_engine import initial_placement_fit as fit  # noqa: E402


def _simulate_clogit(G, b, rng):
    X = rng.normal(size=(G, 4, len(b)))
    U = X @ b
    P = np.exp(U - U.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    winner = np.array([rng.choice(4, p=p) for p in P])
    return X, winner


def test_clogit_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    true = np.array([0.6, -0.4, 0.2])
    X, winner = _simulate_clogit(6000, true, rng)
    b, cov = fit.clogit_fit(X, winner)
    se = np.sqrt(np.diag(cov))
    assert np.all(np.abs(b - true) < 4 * se)
    assert np.all(se < 0.05)


def test_clogit_ignores_game_level_shifts():
    # Adding a per-game constant to a feature must not change the estimate.
    rng = np.random.default_rng(2)
    X, winner = _simulate_clogit(2000, np.array([0.5, 0.3]), rng)
    shifted = X + rng.normal(size=(2000, 1, 2)) * 5
    b1, _ = fit.clogit_fit(X, winner)
    b2, _ = fit.clogit_fit(shifted, winner)
    assert np.allclose(b1, b2, atol=1e-8)


def test_clogit_integer_weights_equal_duplication():
    rng = np.random.default_rng(3)
    X, winner = _simulate_clogit(500, np.array([0.5, -0.2]), rng)
    w = rng.integers(0, 3, 500).astype(float)
    bw, _ = fit.clogit_fit(X, winner, w=w)
    idx = np.repeat(np.arange(500), w.astype(int))
    bd, _ = fit.clogit_fit(X[idx], winner[idx])
    assert np.allclose(bw, bd, atol=1e-8)


def test_fe_ols_recovers_coefficients_despite_game_effects():
    rng = np.random.default_rng(4)
    G, true = 3000, np.array([0.3, -0.7])
    X = rng.normal(size=(G, 4, 2))
    game = rng.normal(size=(G, 1)) * 10 + X.mean(axis=1) @ np.array([[5.0]] * 2).reshape(2, 1)
    y = X @ true + game + rng.normal(size=(G, 4))
    b, cov = fit.fe_ols(X, y)
    se = np.sqrt(np.diag(cov))
    assert np.all(np.abs(b - true) < 4 * se)


def test_usable_features_drops_zero_constant_and_collinear():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(50, 4))
    b = rng.normal(size=(50, 4))
    X = np.stack([a, b, np.zeros((50, 4)), np.ones((50, 4)) * rng.normal(size=(50, 1)), a + b], axis=2)
    keep, dropped = fit._usable_features(X, ["a", "b", "z", "g", "ab"])
    assert keep == [0, 1]
    assert dropped == {
        "z": "all zero",
        "g": "no within-game variation",
        "ab": "collinear with earlier features",
    }


def test_resource_scales():
    feats = ["pips_brick", "pips_lumber", "pips_wool", "pips_grain", "pips_ore",
             "city_pips_pasture", "city_pips_mountains", "pos_1"]
    tr = fit._resource_transforms(feats)
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 1.0, 9.0])
    names, f = tr["relative"]
    assert names == list(fit.RESOURCES)
    assert np.allclose(f(b), [-2, -1, 0, 1, 2])
    assert np.allclose(tr["ratio"][1](b), [1 / 3, 2 / 3, 1, 4 / 3, 5 / 3])
    assert np.allclose(tr["ratio"][1](2 * b), tr["ratio"][1](b))
    assert np.allclose(tr["city_raw"][1](b), [1, 2, 3.5, 4, 6])
    # Bootstrap draws (2-D) transform row-wise.
    assert tr["relative"][1](np.stack([b, b])).shape == (2, 5)
    assert "city_raw" not in fit._resource_transforms(feats[:5])


def test_clogit_reports_convergence():
    rng = np.random.default_rng(7)
    X, winner = _simulate_clogit(800, np.array([0.4, -0.2]), rng)
    info = {}
    fit.clogit_fit(X, winner, info=info)
    assert info["converged"] and info["max_abs_score"] < 1e-6


def _synthetic_csv(path, mode, b_ore, rng, G=600):
    rows = []
    for g in range(G):
        pips = rng.integers(0, 8, size=(4, 5)).astype(float)
        u = 0.2 * pips.sum(axis=1) + b_ore * pips[:, 4] + 0.3 * (np.arange(4) == 3)
        p = np.exp(u - u.max())
        p /= p.sum()
        w = rng.choice(4, p=p)
        for s in range(4):
            r = {
                "task_id": f"g{g}", "mode": mode, "players": 4, "outcome": "completed",
                "seat": s, "setup_position": s, "won": int(s == w),
                "vp_round19": 3 + 0.3 * pips[s].sum() + rng.normal(),
                "total_pips": pips[s].sum(),
            }
            for k, res in enumerate(fit.RESOURCES):
                r[f"pips_{res}"] = pips[s, k]
            rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_run_end_to_end(tmp_path):
    rng = np.random.default_rng(6)
    _synthetic_csv(tmp_path / "ip-base-builder-rows.csv", "base", 0.0, rng)
    _synthetic_csv(tmp_path / "ip-ck-builder-rows.csv", "ck", 0.4, rng)
    out = tmp_path / "out"
    fit.main([str(tmp_path / "ip-base-builder-rows.csv"), str(tmp_path / "ip-ck-builder-rows.csv"),
              "--output", str(out), "--bootstrap", "30"])
    summary = json.loads((out / "summary.json").read_text())
    names = [c["name"] for c in summary["conditions"]]
    assert names == ["base-builder", "ck-builder"]
    base = summary["conditions"][0]
    assert "pips_gold" in base["dropped_features"] and "pos_3" in base["features"]
    ore = [c for c in summary["contrasts"]
           if c["resource"] == "ore" and c["model"] == "win" and c["scale"] == "raw"][0]
    assert ore["verdict"] == "higher"
    assert base["convergence"]["bootstrap_not_converged"] == 0
    cv = base["cv"]["mean_logloss"]
    assert cv["total_pips_seat"] < cv["seat_only"]
    coef = pd.read_csv(out / "coefficients.csv")
    assert {"coef", "raw", "relative", "ratio"} <= set(coef["kind"])
    assert (out / "priorities.png").stat().st_size > 0
