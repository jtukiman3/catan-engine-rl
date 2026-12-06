"""measure.turn_fork: exact post-setup turn-rotation forks and the draft / tempo decomposition."""
import copy

import numpy as np
import pytest

pytest.importorskip("scipy")

from catan_engine import headless
from catan_engine.measure import turn_fork as TF

TUNED = "catan_engine.builder_params:port_route_tuned"


def _setup_env(scenario, n, policy, *, ck=False, seed=5, board_seed=77):
    env = headless.make_env(scenario, n, cities_knights=ck, fast=True, board_seed=board_seed, isolated_dice_rng=True)
    obs = env.reset(seed=seed)
    agents = [headless.resolve_policy(policy)(seed * 1009 + s) for s in range(n)]
    while not TF.setup_complete(env.game):
        a = env.actor
        obs = env.step(a, agents[a].choose_action(obs))["observation"]
    return env, agents


def test_fork_zero_is_the_normal_game():
    task = TF.tasks_for(scenario="base", players=3, policies=[TUNED] * 3, boards=1, seed=42)[0]
    res = TF.fork_board(task)
    assert res["error"] is None and len(res["forks"]) == 3
    row = headless.play_game(task["seed"], [TUNED] * 3, scenario="base", players=3, board_seed=task["board_seed"],
                             isolated_dice_rng=True, stats=False)
    f0 = res["forks"][0]
    assert (f0["winner"], f0["turns"], f0["true_scores"]) == (row["winner"], row["turns"], row["true_scores"])
    # forks share the opening: the features are the end-of-setup state, one per seat
    assert len(res["features"]) == 3 and all(f["total_pips"] > 0 for f in res["features"])


@pytest.mark.parametrize("scenario,ck", [("base", False), ("base", True), ("new-shores", False)])
def test_rotation_sets_first_roller_and_cycles(scenario, ck):
    policy = {("base", False): TUNED, ("base", True): "catan_engine.builder_models:ck_room_builder_full",
              ("new-shores", False): "catan_engine.builder_models:seafarers_room_learned_setup"}[(scenario, ck)]
    n = 4
    env, agents = _setup_env(scenario, n, policy, ck=ck)
    for r in range(n):
        fenv, fagents = copy.deepcopy((env, agents))
        TF.rotate_first_roller(fenv, r)
        assert fenv.actor == r and fenv.game.phase == "roll"
        obs = fenv.observe()
        order = [fenv.game.current_player]
        while fenv.game.turn < 2 * n and fenv.actor is not None:
            before = fenv.game.turn
            a = fenv.actor
            obs = fenv.step(a, fagents[a].choose_action(obs))["observation"]
            if fenv.game.turn != before:
                order.append(fenv.game.current_player)
        assert order[:n + 1] == [(r + j) % n for j in range(n + 1)]


def test_rotation_refuses_mid_game():
    env, agents = _setup_env("base", 3, TUNED)
    obs = env.observe()
    a = env.actor
    env.step(a, agents[a].choose_action(obs))
    with pytest.raises(ValueError):
        TF.rotate_first_roller(env, 1)


def test_decompose_identities():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=4)  # any table
    d = TF.decompose(p)
    assert np.allclose(d["alpha"].sum(), p.mean(axis=1).sum() - 1)
    assert np.allclose(d["alpha"] + d["beta"] + d["gamma_diag"] + (p.mean() - 0.25), d["standard"])
    assert np.allclose(d["gamma"].sum(axis=0), 0) and np.allclose(d["gamma"].sum(axis=1), 0)


def _simulate(B, n, alpha, beta, rng):
    Y = np.zeros((B, n, n))
    for b in range(B):
        for r in range(n):
            eta = np.array([alpha[k] + beta[(k - r) % n] for k in range(n)])
            p = np.exp(eta - eta.max())
            p /= p.sum()
            w = rng.choice(n, p=p)
            Y[b, w, (w - r) % n] = 1
    return Y


def test_logit_recovers_draft_and_tempo():
    rng = np.random.default_rng(3)
    alpha = np.array([0.3, 0.1, -0.1, -0.3])
    beta = np.array([-0.2, 0.0, 0.0, 0.2])
    Y = _simulate(3000, 4, alpha, beta, rng)
    a, t = TF.unpack_logit(TF.logit_fit(Y), 4)
    assert np.allclose(a, alpha - alpha.mean(), atol=0.06)
    assert np.allclose(t, beta - beta.mean(), atol=0.06)
    d = TF.decompose(Y.mean(axis=0))
    assert d["alpha"][0] > 0 > d["alpha"][-1] and d["beta"][-1] > 0 > d["beta"][0]


def test_win_cube_and_analyze(tmp_path):
    out = TF.run(out=tmp_path / "fork", scenario="base", players=3, policy=TUNED, boards=6, seed=9, workers=1)
    rows = TF.read_forks(out)
    assert len(rows) == 6
    Y, kept, skipped = TF.win_cube(rows, 3)
    assert Y.shape[1:] == (3, 3) and np.allclose(Y.sum(axis=(1, 2)), 3)
    res = TF.analyze(out, draws=30, khb_draws=10)
    assert (out / "TURN_FORK.md").exists()
    assert res["boards"] == len(kept)
    assert set(res["khb"]) == {"total_pips", "placement_split", "opening_split"}
    # resumable: a second run plays nothing new
    TF.run(out=out, scenario="base", players=3, policy=TUNED, boards=6, seed=9, workers=1)
    assert len(TF.read_forks(out)) == 6
