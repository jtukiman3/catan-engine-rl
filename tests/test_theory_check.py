"""scripts/compression/compression_theory_check.py: predicted agreement formula, pair-difference variances, top-2 gap stats."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
import compression_theory_check as tc  # noqa: E402


def test_predicted_agreement_limits_and_symmetry():
    assert tc.predicted_agreement(0.0, 1.0) == pytest.approx(0.5)
    assert tc.predicted_agreement(10.0, 1.0) == pytest.approx(1.0)
    assert tc.predicted_agreement(-1.3, 0.7) == pytest.approx(tc.predicted_agreement(1.3, 0.7))
    # Phi(1)^2 + Phi(-1)^2
    p = 0.8413447460685429
    assert tc.predicted_agreement(1.0, 1.0) == pytest.approx(p ** 2 + (1 - p) ** 2)
    # degenerate sigma: deterministic
    assert tc.predicted_agreement(0.0, 0.0) == 1.0
    assert tc.predicted_agreement(0.3, 0.0) == 1.0
    z = np.linspace(0, 4, 9)
    assert np.all(np.diff(tc.predicted_agreement(z, 1.0)) > 0)


def test_predicted_agreement_matches_simulation():
    rng = np.random.default_rng(0)
    mu, sigma = 0.4, 0.5
    d = rng.normal(mu, sigma, (200_000, 2)) > 0
    emp = np.mean(d[:, 0] == d[:, 1])
    assert tc.predicted_agreement(mu, sigma) == pytest.approx(emp, abs=0.005)


def test_binary_agreement_counts_retrain_pairs():
    assert tc.binary_agreement(np.array([True, True, True])) == 1.0
    assert tc.binary_agreement(np.array([True, False])) == 0.0
    # 3 of 4: same-winner pairs = C(3,2) = 3 of C(4,2) = 6
    assert tc.binary_agreement(np.array([True, True, True, False])) == pytest.approx(0.5)


def test_pair_diff_variances():
    S = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 2.0], [2.0, 1.0, 2.0]])
    i, j, v = tc.pair_diff_variances(S)
    assert list(zip(i, j)) == [(0, 1), (0, 2), (1, 2)]
    assert v[0] == pytest.approx(np.var([1.0, 3.0, 1.0], ddof=1))
    assert v[1] == pytest.approx(np.var([-1.0, 1.0, 0.0], ddof=1))
    assert v[2] == pytest.approx(np.var([-2.0, -2.0, -1.0], ddof=1))
    # a constant shift of all options in a retrain does not change any difference variance
    _, _, v2 = tc.pair_diff_variances(S + np.array([[5.0], [-3.0], [0.0]]))
    np.testing.assert_allclose(v, v2)


def test_top2_gap_and_tie_rule():
    S = np.array([[0.0, 1.0, 0.9], [0.0, 0.8, 1.0], [0.0, 1.2, 1.0], [0.0, 1.0, 1.0]])
    t = tc.top2_gap(S)
    assert (t["a"], t["b"]) == (1, 2)
    gap = S[:, 1] - S[:, 2]
    assert t["mu"] == pytest.approx(gap.mean())
    assert t["sigma"] == pytest.approx(gap.std(ddof=1))
    # winners: option 1 wins rows 0, 2 and the tie in row 3 (first index) -> 3 of 4
    assert t["obs_top2"] == pytest.approx(0.5)


def test_top2_runner_up_skips_identical_options():
    # options 0 and 1 identical in every retrain (e.g. roads raw features cannot separate): runner-up is option 2
    S = np.array([[1.0, 1.0, 0.5, 0.0], [2.0, 2.0, 2.5, 0.0], [1.5, 1.5, 1.0, 0.0]])
    t = tc.top2_gap(S)
    assert (t["a"], t["b"], t["skipped_identical"]) == (0, 2, 1)
    assert t["sigma"] > 0
