"""Compressed-state sample reduction: martingale covariates (luck, state_luck), MLMC early truncation, and the
isolated dice stream (isolated_dice_rng) for common random numbers."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from catan_engine import experiments as ex
from catan_engine.headless import make_env, play_game
from catan_engine.luck import TERMS
from catan_engine.measure import adjust as E
from catan_engine.measure import martingale as MG
from catan_engine.measure import mlmc as ML
from catan_engine.measure import points as P
from catan_engine.rl import SeafarersEnv, _state_value
from catan_engine.seafarers import SeafarersGame

ROUNDS = E.STANDARD_ROUNDS


# ---------------------------------------------------------------------- treatment points

@pytest.mark.parametrize("point, covariate", [("setup", "post_setup"), ("play", "round:15"), ("board", "board"),
                                              ("play", "round:5")])
def test_static_post_treatment_covariates_are_still_refused(point, covariate):
    with pytest.raises(P.LeakageError):
        P.resolve(P.parse_point(point), ["seat", covariate])


@pytest.mark.parametrize("point", ["board", "setup", "play", "turn:7"])
@pytest.mark.parametrize("family", ["luck", "state_luck", "state_luck:pls", "state_luck:ridge"])
def test_martingale_families_are_legal_at_every_point(point, family):
    chosen = P.resolve(P.parse_point(point), ["seat", family])
    assert chosen == ["seat", family]
    # auto stays the static legal set
    assert not any(MG.is_martingale(c) for c in P.resolve(P.parse_point(point), "auto"))


def test_one_martingale_family_at_a_time_and_dice_still_refused():
    with pytest.raises(ValueError, match="one martingale family"):
        P.resolve(P.parse_point("play"), ["luck", "state_luck"])
    with pytest.raises(P.LeakageError, match="use the zero-mean martingale family"):
        P.resolve(P.parse_point("setup"), ["dice"])


# ---------------------------------------------------------------------- synthetic games

def synthetic_units(boards=200, players=3, tau=0.4, tau_late=0.0, seed=0, luck_scale=1.0):
    """Boards x all rotations. Seat strength b (board-seat, shared by rotations); policy A gets +tau at setup
    (shifts every state from round 0) and +tau_late after round 10 (no state sees it). Per window k, every
    seat draws zero-mean luck L_k; the state at window k's start is b + tau_A + sum_{j<k} L_j (+ a noise
    field); the winner maximises the final strength + all luck + Gumbel noise."""
    rng = np.random.default_rng(seed)
    G = boards * players
    game = np.repeat(np.arange(G), players)
    seat = np.tile(np.arange(players), G)
    board_of_game = np.arange(G) // players
    rotation = np.arange(G) % players
    is_a = seat == rotation[game]
    b = rng.normal(size=(boards, players))[board_of_game[game], seat]
    W = len(ROUNDS)
    L = rng.normal(size=(len(game), W)) * luck_scale
    base = b + tau * is_a
    cum_luck = np.concatenate([np.zeros((len(game), 1)), np.cumsum(L, 1)], 1)   # [U, W+1]
    final = base + cum_luck[:, -1] + tau_late * is_a + rng.gumbel(size=len(game)) * 0.7
    winner = np.argmax(final.reshape(G, players), 1)
    won = (winner[game] == seat).astype(float)
    cum = np.zeros((len(game), W + 1, len(TERMS)))
    cum[:, :, TERMS.index("prod")] = cum_luck
    covariates = {}
    for k, r in enumerate(ROUNDS):
        state = np.stack([base + cum_luck[:, k], rng.normal(size=len(game))], 1)
        covariates["post_setup" if r == 0 else f"round:{r}"] = (state, ["s", "noise"])
    covariates["seat"] = (np.eye(players)[seat], [f"seat.{s}" for s in range(players)])
    covariates["_luck_cum"] = (cum.reshape(len(game), -1), [f"c{i}" for i in range(cum[0].size)])
    covariates["_luck_steps"] = (np.tile(np.array([0, 10, 20, 30, 40, 60.0]), (len(game), 1)), ["s"] * 6)
    policy = np.where(is_a, "A", "B").astype(object)
    games = [{"task_id": f"g{g}", "board_index": int(board_of_game[g])} for g in range(G)]
    spec = {"lineup": ["A", "B", "B"], "rules": {"players": players}}
    return E.Units(Path("."), spec, players, games, game, seat, policy, won, final, board_of_game, covariates,
                   {"finished_games": G, "dropped": []})


def _est(units, covariates, point="setup", seed=0):
    fitted = E.fit(units, P.parse_point(point), covariates, "win", seed=seed)
    return E.policy_estimate(fitted, "A", draws=200, seed=seed)


def test_static_round10_is_biased_while_luck_and_state_luck_are_unbiased_and_reduce_variance():
    rows = {k: [] for k in ("naive", "static10", "luck", "state", "ridge")}
    vr = {k: [] for k in ("luck", "state", "ridge")}
    balance = []
    for s in range(8):
        u = synthetic_units(tau=1.0, seed=s)
        e_naive = _est(u, [], seed=s)
        rows["naive"].append(e_naive["naive"]["mean"])
        rows["static10"].append(_est(u, ["seat", "round:10"], seed=s)["adjusted"]["mean"])   # forced (fit direct)
        for key, fam in (("luck", "luck"), ("state", "state_luck"), ("ridge", "state_luck:ridge")):
            e = _est(u, ["seat", fam], seed=s)
            rows[key].append(e["adjusted"]["mean"])
            vr[key].append(e["variance_reduction"])
            balance.append(e["balance"]["ok"])
    naive = np.array(rows["naive"])
    assert naive.mean() > 0.08                                 # a real effect
    assert np.mean(rows["static10"]) < naive.mean() / 2        # the static post-treatment state absorbs it
    for key in ("luck", "state", "ridge"):
        diff = np.array(rows[key]) - naive
        assert abs(diff.mean()) < 3 * diff.std(ddof=1) / np.sqrt(len(diff)) + 0.01, key
        assert min(vr[key]) > 1.2, (key, vr[key])
        assert np.std(rows[key]) < np.std(naive)
    assert np.mean(balance) > 0.8


def test_martingale_part_has_no_intercept_and_zero_mean_under_the_null():
    """Pure-luck A/A (tau = 0): the martingale prediction averages ~0 and the estimate covers 0."""
    covered, mart_means = 0, []
    for s in range(10):
        u = synthetic_units(boards=120, tau=0.0, seed=100 + s)
        # one random rotation per board (the A/A design): A sits in a uniformly random seat
        rng = np.random.default_rng(s)
        keep = [b * 3 + int(rng.integers(3)) for b in range(120)]
        sub = u.subset(games=keep)
        f = E.fit(sub, P.parse_point("play"), ["seat", "luck"], "win", seed=s)
        mart_means.append(float(np.mean(f.m - E.fit(sub, P.parse_point("play"), ["seat"], "win", seed=s).m)))
        e = E.policy_estimate(f, "A", draws=300, seed=s)
        covered += e["adjusted"]["lo"] <= 0 <= e["adjusted"]["hi"]
    assert covered >= 8
    assert abs(np.mean(mart_means)) < 0.01


def test_luck_windows_and_state_transforms_shapes():
    u = synthetic_units(boards=20)
    cum = E.luck_cum(u)
    card, vp = MG.windows(cum)
    assert card.shape == (len(u.game), len(ROUNDS)) and np.allclose(vp, 0)
    L, names = MG.luck_matrix(cum, u.game, u.players)
    assert L.shape[1] == len(names) == 44
    p = np.full(card.shape, 0.5)
    phi = np.zeros(card.shape + (2,))
    S, snames = MG.state_matrix(cum, u.game, p, phi)
    assert S.shape[1] == len(snames) == 40
    assert np.allclose(S[:, :len(ROUNDS)], 0.25 * card)


# ---------------------------------------------------------------------- MLMC

def test_mlmc_is_unbiased_when_the_surrogate_is_not():
    u = synthetic_units(boards=240, tau=0.3, tau_late=0.6, seed=7)
    naive = E.policy_estimate(E.fit(u, P.parse_point("setup"), [], "win"), "A", draws=100)["naive"]["mean"]
    B = 240
    full = ML.mlmc_estimate(u, "A", 10, 1.0, full=np.ones(B, bool))
    assert full["theta"] == pytest.approx(naive, abs=1e-12)       # alpha = 1: exactly the naive estimate
    assert full["surrogate_only"] < naive - 0.05                    # the late effect is invisible at round 10
    rng = np.random.default_rng(0)
    thetas, ses, lucky = [], [], []
    for _ in range(60):
        o = ML.mlmc_estimate(u, "A", 10, 0.5, rng=rng)
        thetas.append(o["theta"])
        ses.append(o["se"])
        assert o["cost_fraction"] == pytest.approx(0.5 * 40 / 60 + 20 / 60, abs=0.02)
    thetas = np.array(thetas)
    assert abs(thetas.mean() - naive) < 4 * thetas.std(ddof=1) / np.sqrt(len(thetas)) + 0.005
    # with zero-mean luck after R removed on the finished boards: still centred, less spread
    rng = np.random.default_rng(0)
    th_l = np.array([ML.mlmc_estimate(u, "A", 10, 0.5, rng=rng, luck_after=True)["theta"] for _ in range(60)])
    assert abs(th_l.mean() - naive) < 4 * th_l.std(ddof=1) / np.sqrt(len(th_l)) + 0.005
    assert th_l.std() < thetas.std()


def test_mlmc_variance_formula_and_neyman_allocation():
    rng = np.random.default_rng(1)
    B = 400
    board = np.repeat(np.arange(B), 2)
    v = rng.normal(size=B)[board] * 0.3
    y = v + rng.normal(size=2 * B)
    S = np.zeros(B, bool)
    S[rng.choice(B, 100, replace=False)] = True
    o = ML.estimate(np.where(S[board], y, np.nan), v, board, S, draws=300, seed=2)
    assert o["full_boards"] == 100 and o["se"] > 0
    assert o["boot_se"] == pytest.approx(o["se"], rel=0.35)
    a = ML.neyman_alpha(o["var_v"], o["cov_vd"], o["var_d"], c_early=1.0, c_late=1.0, B=B)
    assert 2 / B <= a <= 1
    assert ML.neyman_alpha(1.0, 0.0, 1e-6, 1.0, 1.0, B) < 0.05          # a perfect surrogate: finish few
    assert ML.neyman_alpha(1e-9, 0.0, 1.0, 1.0, 1.0, B) == 1.0          # a useless one: finish all


# ---------------------------------------------------------------------- isolated dice stream

def _rolls(policies, seed, *, isolated, scenario="base", ck=False, limit=40):
    env = make_env(scenario, len(policies), cities_knights=ck, isolated_dice_rng=isolated)
    obs = env.reset(seed=seed)
    from catan_engine.headless import resolve_policy
    agents = [resolve_policy(p)(seed * 1009 + s) for s, p in enumerate(policies)]
    out = []
    while env.actor is not None and len(out) < limit:
        actor = env.actor
        action = agents[actor].choose_action(obs)
        before = env.game.roll_counts.copy() if hasattr(env.game, "roll_counts") else None
        obs = env.step(actor, action)["observation"]
        if action["type"] == "roll" or (action["type"] == "play_progress" and action.get("card") == "ALCHEMIST"):
            out.append((tuple(env.game.last_roll), getattr(env.game, "last_event", None)))
    return out


def test_default_games_are_unchanged_and_have_no_dice_stream():
    a = SeafarersGame("base", 4, seed=5)
    b = SeafarersGame("base", 4, seed=5, isolated_dice_rng=False)
    assert "dice_rng" not in vars(a) and "dice_rng" not in vars(b)
    assert json.dumps(_state_value(vars(a))) == json.dumps(_state_value(vars(b)))
    row = play_game(77, ["builder"] * 3, keep_replay=True)
    assert "isolated_dice_rng" not in row and "isolated_dice_rng" not in row["replay"]
    SeafarersEnv.replay(row["replay"], fast=True)   # verifies the fingerprint


STORED = Path(__file__).resolve().parents[1] / "work" / "experiments" / "port-route-base-3p"


@pytest.mark.skipif(not STORED.exists(), reason="stored experiment run not on this machine")
def test_stored_replays_still_reproduce_their_fingerprints():
    rows = [json.loads(line) for line in gzip.open(STORED / "games.jsonl.gz", "rt")][:6]
    for row in rows:
        with gzip.open(STORED / row["replay_file"], "rt") as handle:
            SeafarersEnv.replay(json.load(handle), fast=True)   # raises if the fingerprint moved


def test_isolated_rolls_are_common_across_policies_and_replay():
    shared = [_rolls(p, 31, isolated=False) for p in (["builder"] * 3, ["random", "builder", "weighted"])]
    iso = [_rolls(p, 31, isolated=True) for p in (["builder"] * 3, ["random", "builder", "weighted"])]
    n = min(len(iso[0]), len(iso[1]))
    assert n >= 20 and iso[0][:n] == iso[1][:n]                 # the k-th roll is the same whatever was played
    assert shared[0][:n] != shared[1][:n]                       # (the shared stream de-synchronises)
    row = play_game(31, ["builder"] * 3, keep_replay=True, isolated_dice_rng=True)
    assert row["isolated_dice_rng"] is True and row["replay"]["isolated_dice_rng"] is True
    env = SeafarersEnv.replay(row["replay"], fast=True)
    assert "dice_rng" in vars(env.game)


def test_isolated_ck_event_die_is_on_the_dice_stream():
    a = _rolls(["catan_engine.builder_models:ck_room_builder"] * 3, 12, isolated=True, ck=True, limit=25)
    b = _rolls(["random"] * 3, 12, isolated=True, ck=True, limit=25)
    n = min(len(a), len(b))
    assert n >= 10 and a[:n] == b[:n] and all(e is not None for _, e in a[:n])


def test_isolated_stream_is_independent_of_other_draws():
    g1 = SeafarersGame("base", 3, seed=9, isolated_dice_rng=True)
    g2 = SeafarersGame("base", 3, seed=9, isolated_dice_rng=True)
    for _ in range(17):   # steals, shuffles, ... consume the main stream only
        g2.rng.random()
    assert [g1._isolated_roll() for _ in range(10)] == [g2._isolated_roll() for _ in range(10)]
    with pytest.raises(ValueError):
        SeafarersGame("base", 3, seed=9, isolated_dice_rng=1)


def _next_rolls(game, k=12):
    g = deepcopy(game)
    return [g._isolated_roll() for _ in range(k)]


def test_determinizations_reseed_the_dice_stream_no_future_leak():
    from catan_engine.counterfactual import reseed
    from catan_engine.decision_bank import determinize_game
    env = make_env("base", 3, isolated_dice_rng=True)
    env.reset(seed=4)
    from catan_engine.headless import resolve_policy
    agents = [resolve_policy("builder")(s) for s in range(3)]
    obs = env.observe() if hasattr(env, "observe") else None
    while env.actor is not None and env.game.phase.startswith("setup"):
        obs = env.step(env.actor, agents[env.actor].choose_action(env.observe(env.actor)))["observation"]
    game = env.game
    truth = _next_rolls(game)
    # counterfactual.reseed: the copy's future dice are fresh chance
    for seed in range(3):
        clone = deepcopy(game)
        reseed(clone, seed, {}, {t: len(d) for t, d in clone.progress_decks.items()})
        assert [clone._isolated_roll() for _ in range(12)] != truth
    # decision_bank.determinize_game: same
    det = determinize_game(game, 0, 123, env.history)
    assert [det._isolated_roll() for _ in range(12)] != truth
    # the real game's stream was not touched
    assert _next_rolls(game) == truth
    # observations never carry the stream (native search determinizes from observations only)
    text = json.dumps(env.observe(0), default=str)
    assert "dice_rng" not in text and "Random" not in text


def test_isolated_dice_in_experiment_specs_keeps_existing_identities():
    base = {"name": "iso", "question": "q?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "domestic_trade": False},
            "boards": {"mode": "random", "count": 2, "seed": 3}, "lineup": ["random", "random", "weighted"]}
    off = {**base, "rules": {**base["rules"], "isolated_dice_rng": False}}
    on = {**base, "rules": {**base["rules"], "isolated_dice_rng": True}}
    r0, r_off, r_on = ex.resolve(base), ex.resolve(off), ex.resolve(on)
    assert "isolated_dice_rng" not in r0["rules"] and r_off["identity"] == r0["identity"]
    assert r_on["rules"]["isolated_dice_rng"] is True and r_on["identity"] != r0["identity"]
    assert any("isolated_dice_rng" in e for e in ex.validate({**on, "backend": "rust"}))
    assert any("isolated_dice_rng" in e for e in ex.validate({**base, "rules": {**base["rules"],
                                                                                 "isolated_dice_rng": "yes"}}))
    with pytest.raises(ValueError, match="python backend"):
        make_env("base", 3, backend="rust", isolated_dice_rng=True)


def test_isolated_run_task_records_and_verifies(tmp_path):
    spec = {"name": "iso-run", "question": "q?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "domestic_trade": False, "isolated_dice_rng": True},
            "boards": {"mode": "random", "count": 1, "seed": 3}, "lineup": ["weighted", "weighted", "random"],
            "record": {"replays": True, "decision_timing": False}}
    resolved = ex.resolve(spec)
    task = ex.expand(resolved)[0]
    row = ex.run_task(task, resolved)
    assert row["outcome"] in ("completed", "truncated") and row["replay"]["isolated_dice_rng"] is True


def test_window_boundaries_are_stopping_times():
    """A game that ended before round 10 (3 players: turn 30) puts everything after its last boundary into
    the window that was running when it ended; later windows are empty. The boundary is never 'the last turn
    start before the end' (that would give the game-ending turn its own, biased, window)."""
    n = 3
    snap_turns = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]          # turn starts; the game ends during turn 28
    cum = [[[float(t)] * n for _ in TERMS] for t in snap_turns]
    results = {"g0": {"verified": True, "turns": snap_turns, "steps": [10 * t for t in snap_turns], "cum": cum,
                      "final": [[100.0] * n for _ in TERMS], "final_steps": 999}}
    game = np.zeros(n, dtype=int)
    seat = np.arange(n)
    # the extract's state rows: round 0 -> turn 0, round 5 -> turn 15, later rounds -> its last row (turn 27)
    state_turn = {0: np.zeros(n), 5: np.full(n, 15), 10: np.full(n, 27), 15: np.full(n, 27), 20: np.full(n, 27)}
    c, steps, bad = MG.luck_blocks([{"task_id": "g0"}], game, seat, n, state_turn, results)
    assert bad == []
    prod = TERMS.index("prod")
    assert c[0, :, prod].tolist() == [0.0, 15.0, 100.0, 100.0, 100.0, 100.0]
    card, _ = MG.windows(c)
    assert card[0, 1] == pytest.approx(85 * len([t for t in TERMS if t in ("prod", "block", "seven_discard",
                                                                          "seven_rob", "steal", "dev_knight",
                                                                          "progress_draw", "fog_cards")]))
    assert np.all(card[0, 2:] == 0)
    assert steps[0].tolist() == [0, 150, 999, 999, 999, 999]
    # a state row that is not the round's first turn start is a mismatch: the game is dropped
    bad_turns = {**state_turn, 5: np.full(n, 18)}
    assert MG.luck_blocks([{"task_id": "g0"}], game, seat, n, bad_turns, results)[2] == [0]
