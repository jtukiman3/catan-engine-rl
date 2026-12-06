"""Tests for dynamic_objectives, state_value_mlp, dynamic_base, and dynamic_seafarers."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import random

import numpy as np
import pytest

from catan_engine import headless
from catan_engine.carbon_policies import _seafarers_carbon_body, base_carbon, seafarers_carbon
from catan_engine.dynamic_objectives import (
    DEFAULT_PRIOR_BASE,
    DEFAULT_PRIOR_SEAFARERS,
    DynamicBasePolicy,
    DynamicBaseSearch,
    DynamicSeafarersBuilder,
    DynamicSeafarersPUCT,
    DynamicSeafarersRollout,
    STATE_FEATURE_NAMES,
    StateValueMLP,
    ZERO_THETA,
    base_dynamic,
    base_dynamic_mlp,
    base_dynamic_search,
    features_from_view,
    seafarers_dynamic,
    seafarers_dynamic_mlp,
    seafarers_dynamic_puct,
    seafarers_dynamic_rollout,
    seafarers_dynamic_search,
)
from catan_engine.seafarers_bots import bot_observation
from catan_engine.state_value_mlp import fit_state_value_mlp


def _play_trace(scenario: str, players: int, factories: list, *, seed: int, board_seed: int,
                backend: str = "rust", max_steps: int = 4000, disable_rollout_budget: bool = False):
    env = headless.make_env(
        scenario,
        players,
        domestic_trade=False,
        backend=backend,
        board_seed=board_seed,
        max_steps=max_steps,
    )
    obs = env.reset(seed=seed)
    bots = [fac(seed * 1009 + seat) for seat, fac in enumerate(factories)]
    if disable_rollout_budget:
        for bot in bots:
            inner = getattr(bot, "policy", bot)
            if hasattr(inner, "time_budget_s"):
                inner.time_budget_s = None
    trace: list[tuple[int, dict]] = []
    while env.actor is not None and not env.truncated:
        actor = env.actor
        action = bots[actor].choose_action(obs)
        trace.append((actor, action))
        obs = env.step(actor, action)["observation"]
    return env, trace


def test_zero_theta_bit_identity_base_3p_and_4p():
    for players in (3, 4):
        seed = 11 + players
        board_seed = 17 + players
        env_ref, trace_ref = _play_trace(
            "base",
            players,
            [base_carbon] * players,
            seed=seed,
            board_seed=board_seed,
        )
        env_dyn, trace_dyn = _play_trace(
            "base",
            players,
            [lambda s: DynamicBasePolicy(s, theta=ZERO_THETA)] * players,
            seed=seed,
            board_seed=board_seed,
        )
        assert env_ref.terminated and env_dyn.terminated
        assert env_ref.game.winner is not None
        assert env_dyn.game.winner == env_ref.game.winner
        assert env_dyn.steps == env_ref.steps > 0
        assert trace_dyn == trace_ref


def test_zero_theta_bit_identity_seafarers_3p_and_4p():
    for players in (3, 4):
        seed = 13 + players
        board_seed = 23 + players
        env_ref, trace_ref = _play_trace(
            "new-shores",
            players,
            [_seafarers_carbon_body] * players,
            seed=seed,
            board_seed=board_seed,
        )
        env_dyn, trace_dyn = _play_trace(
            "new-shores",
            players,
            [lambda s: DynamicSeafarersBuilder(s, theta=ZERO_THETA)] * players,
            seed=seed,
            board_seed=board_seed,
        )
        assert env_ref.terminated and env_dyn.terminated
        assert env_ref.game.winner is not None
        assert env_dyn.game.winner == env_ref.game.winner
        assert env_dyn.steps == env_ref.steps > 0
        assert trace_dyn == trace_ref


def _make_synthetic_mlp(seed: int = 42) -> StateValueMLP:
    rng = np.random.default_rng(seed)
    d_in = len(STATE_FEATURE_NAMES)
    return StateValueMLP(
        mean=np.zeros(d_in, dtype=np.float32),
        std=np.ones(d_in, dtype=np.float32),
        w1=rng.normal(0.0, 0.25, size=(d_in, 32)).astype(np.float32),
        b1=rng.normal(0.0, 0.05, size=(32,)).astype(np.float32),
        w2=rng.normal(0.0, 0.25, size=(32, 16)).astype(np.float32),
        b2=rng.normal(0.0, 0.05, size=(16,)).astype(np.float32),
        w3=rng.normal(0.0, 0.25, size=(16, 1)).astype(np.float32),
        b3=np.zeros(1, dtype=np.float32),
        metadata={"synthetic": True},
    )


def _advance_to_midgame_state(scenario: str, players: int, *, seed: int, board_seed: int):
    env = headless.make_env(
        scenario,
        players,
        domestic_trade=False,
        backend="python",
        board_seed=board_seed,
        max_steps=4000,
    )
    obs = env.reset(seed=seed)
    factory = base_carbon if scenario == "base" else seafarers_carbon
    bots = [factory(seed * 1009 + i) for i in range(players)]

    while env.actor is not None and not env.truncated:
        actor = env.actor
        game = env.game
        if game.phase == "action" and game.turn >= 20 and len(obs["action_templates"]) >= 3:
            opponents = [p for p in game.players if p.id != actor]
            non_empty_opps = [p for p in opponents if sum(p.resources.values()) > 0]
            opp_pool = [r for p in opponents for r, cnt in p.resources.items() for _ in range(cnt)]
            has_fog_ok = True
            if scenario == "fog-islands":
                undisc = [
                    game.fog_truth[hid]
                    for hid in game.fog_truth
                    if hid not in game.discovered_fog
                ]
                has_fog_ok = len(set(undisc)) >= 2
            if (
                len(non_empty_opps) >= 2
                and len(set(opp_pool)) >= 2
                and len(set(game.development_deck)) >= 2
                and has_fog_ok
            ):
                return env, actor
        obs = env.step(actor, bots[actor].choose_action(obs))["observation"]

    raise AssertionError(f"failed to reach suitable mid-game state for {scenario}")


def _scramble_hidden_state(game, actor: int, seed: int = 999):
    scrambled = deepcopy(game)
    rng = random.Random(seed)

    # 1. Reshuffle opponent hands across opponents, preserving every opponent's public total
    #    hand count and the public bank counts.
    opponents = [p for p in scrambled.players if p.id != actor]
    orig_hands = {p.id: dict(p.resources) for p in opponents}
    orig_totals = {p.id: sum(p.resources.values()) for p in opponents}
    pool = [r for p in opponents for r, cnt in p.resources.items() for _ in range(cnt)]
    assert len(set(pool)) >= 2

    changed_hands = False
    for _ in range(32):
        rng.shuffle(pool)
        idx = 0
        for p in opponents:
            for r in p.resources:
                p.resources[r] = 0
            n_cards = orig_totals[p.id]
            for r in pool[idx : idx + n_cards]:
                p.resources[r] += 1
            idx += n_cards
        if any(dict(p.resources) != orig_hands[p.id] for p in opponents):
            changed_hands = True
            break
    assert changed_hands
    for p in opponents:
        assert sum(p.resources.values()) == orig_totals[p.id]
    assert scrambled.bank == game.bank
    assert scrambled.players[actor].resources == game.players[actor].resources

    # 2. Reshuffle hidden development deck while preserving deck composition.
    orig_deck = list(scrambled.development_deck)
    for _ in range(32):
        rng.shuffle(scrambled.development_deck)
        if scrambled.development_deck != orig_deck:
            break
    assert scrambled.development_deck != orig_deck
    assert Counter(scrambled.development_deck) == Counter(orig_deck)

    # 3. Permute undiscovered fog hexes (Fog Islands) without touching discovered fog.
    if scrambled.fog_truth:
        undisc_keys = sorted(
            hid for hid in scrambled.fog_truth if hid not in scrambled.discovered_fog
        )
        orig_vals = [scrambled.fog_truth[k] for k in undisc_keys]
        perm_vals = list(orig_vals)
        for _ in range(32):
            rng.shuffle(perm_vals)
            if perm_vals != orig_vals:
                break
        for k, val in zip(undisc_keys, perm_vals):
            scrambled.fog_truth[k] = val
        assert scrambled.fog_truth != game.fog_truth
        assert scrambled.discovered_fog == game.discovered_fog

    return scrambled


def test_no_hidden_information_leak_base_and_seafarers():
    mlp = _make_synthetic_mlp(seed=42)

    # --- Base 4p ---
    env_base, actor_base = _advance_to_midgame_state("base", 4, seed=5, board_seed=19)
    scrambled_base = _scramble_hidden_state(env_base.game, actor_base, seed=101)
    obs_b1 = {**bot_observation(env_base.game, actor_base), "step": env_base.steps}
    obs_b2 = {**bot_observation(scrambled_base, actor_base), "step": env_base.steps}

    feat_b1 = features_from_view(obs_b1)
    feat_b2 = features_from_view(obs_b2)
    assert np.array_equal(feat_b1, feat_b2)
    assert mlp.predict_view(obs_b1) == mlp.predict_view(obs_b2)

    pol_b1 = DynamicBasePolicy(101, theta=DEFAULT_PRIOR_BASE, mlp_eval=mlp, mlp_alpha=0.25)
    pol_b2 = DynamicBasePolicy(101, theta=DEFAULT_PRIOR_BASE, mlp_eval=mlp, mlp_alpha=0.25)
    assert pol_b1.choose_action(obs_b1) == pol_b2.choose_action(obs_b2)

    srch_b1 = DynamicBaseSearch(
        DynamicBasePolicy(101, theta=DEFAULT_PRIOR_BASE, mlp_eval=mlp, mlp_alpha=0.25)
    )
    srch_b2 = DynamicBaseSearch(
        DynamicBasePolicy(101, theta=DEFAULT_PRIOR_BASE, mlp_eval=mlp, mlp_alpha=0.25)
    )
    assert srch_b1.choose_action(obs_b1) == srch_b2.choose_action(obs_b2)

    # --- Seafarers Fog Islands 4p ---
    env_fog, actor_fog = _advance_to_midgame_state("fog-islands", 4, seed=7, board_seed=29)
    scrambled_fog = _scramble_hidden_state(env_fog.game, actor_fog, seed=202)
    obs_f1 = {**bot_observation(env_fog.game, actor_fog), "step": env_fog.steps}
    obs_f2 = {**bot_observation(scrambled_fog, actor_fog), "step": env_fog.steps}

    feat_f1 = features_from_view(obs_f1)
    feat_f2 = features_from_view(obs_f2)
    assert np.array_equal(feat_f1, feat_f2)
    assert mlp.predict_view(obs_f1) == mlp.predict_view(obs_f2)

    sf_b1 = DynamicSeafarersBuilder(202, theta=DEFAULT_PRIOR_SEAFARERS, mlp_eval=mlp, mlp_alpha=0.25)
    sf_b2 = DynamicSeafarersBuilder(202, theta=DEFAULT_PRIOR_SEAFARERS, mlp_eval=mlp, mlp_alpha=0.25)
    assert sf_b1.choose_action(obs_f1) == sf_b2.choose_action(obs_f2)

    puct_1 = DynamicSeafarersPUCT(
        202,
        theta=DEFAULT_PRIOR_SEAFARERS,
        iterations=8,
        depth=2,
        mlp_eval=mlp,
        mlp_alpha=0.25,
    )
    puct_2 = DynamicSeafarersPUCT(
        202,
        theta=DEFAULT_PRIOR_SEAFARERS,
        iterations=8,
        depth=2,
        mlp_eval=mlp,
        mlp_alpha=0.25,
    )
    assert puct_1.choose_action(obs_f1) == puct_2.choose_action(obs_f2)

    roll_1 = DynamicSeafarersRollout(
        202,
        theta=DEFAULT_PRIOR_SEAFARERS,
        top_k=3,
        determinizations=2,
        horizon=1,
        time_budget_s=None,
        mlp_eval=mlp,
        mlp_alpha=0.25,
    )
    roll_2 = DynamicSeafarersRollout(
        202,
        theta=DEFAULT_PRIOR_SEAFARERS,
        top_k=3,
        determinizations=2,
        horizon=1,
        time_budget_s=None,
        mlp_eval=mlp,
        mlp_alpha=0.25,
    )
    assert roll_1.choose_action(obs_f1) == roll_2.choose_action(obs_f2)


def test_all_factories_smoke_and_determinism_3p_4p():
    base_factories = (base_dynamic, base_dynamic_mlp, base_dynamic_search)
    for factory in base_factories:
        for players in (3, 4):
            seed = 7 if players == 3 else 9
            board_seed = 19 if players == 3 else 21
            lineup = [factory] + [base_carbon] * (players - 1)
            env1, trace1 = _play_trace("base", players, lineup, seed=seed, board_seed=board_seed)
            env2, trace2 = _play_trace("base", players, lineup, seed=seed, board_seed=board_seed)
            assert env1.terminated and env1.game.winner is not None
            assert env2.terminated and env2.game.winner == env1.game.winner
            assert env1.steps == env2.steps > 0
            assert trace1 == trace2

    sf_factories = (
        seafarers_dynamic,
        seafarers_dynamic_mlp,
        seafarers_dynamic_puct,
        seafarers_dynamic_rollout,
        seafarers_dynamic_search,
    )
    for factory in sf_factories:
        for players in (3, 4):
            seed = 2 if players == 3 else 4
            board_seed = 2 if players == 3 else 4
            lineup = [factory] + [seafarers_carbon] * (players - 1)
            env1, trace1 = _play_trace(
                "new-shores",
                players,
                lineup,
                seed=seed,
                board_seed=board_seed,
                disable_rollout_budget=True,
            )
            env2, trace2 = _play_trace(
                "new-shores",
                players,
                lineup,
                seed=seed,
                board_seed=board_seed,
                disable_rollout_budget=True,
            )
            assert env1.terminated and env1.game.winner is not None
            assert env2.terminated and env2.game.winner == env1.game.winner
            assert env1.steps == env2.steps > 0
            assert trace1 == trace2


def test_mlp_fit_and_roundtrip(tmp_path):
    rng = np.random.default_rng(12345)
    n_groups = 25
    rows_per_group = 16
    n_samples = n_groups * rows_per_group
    d_in = len(STATE_FEATURE_NAMES)

    X = rng.normal(0.0, 1.0, size=(n_samples, d_in)).astype(np.float32)
    groups = np.repeat(np.arange(n_groups), rows_per_group)
    logits = (
        1.5 * X[:, 1]
        + 1.2 * X[:, 2]
        - 1.0 * X[:, 4]
        + 1.4 * X[:, 6] * X[:, 7]
        - 0.6 * (X[:, 12] ** 2)
        + 0.3 * rng.normal(size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n_samples) < probs).astype(np.float64)

    model, metrics = fit_state_value_mlp(
        X,
        y,
        groups,
        seed=7,
        epochs=80,
        lr=5e-3,
        l2=1e-3,
        batch_size=64,
        val_frac=0.2,
    )

    assert metrics["n_train"] > 0 and metrics["n_val"] > 0
    assert metrics["n_train"] + metrics["n_val"] == n_samples
    assert metrics["val_auc"] > 0.75
    assert 0.0 < metrics["val_bce"] < 0.7
    assert 0.0 < metrics["val_brier"] < 0.25
    assert model.metadata["d_in"] == d_in
    assert model.metadata["feature_names"] == list(STATE_FEATURE_NAMES)

    ckpt = tmp_path / "state-value-mlp.npz"
    model.save(ckpt)
    loaded = StateValueMLP.load(ckpt)

    batch_orig = model.predict_proba(X[:32])
    batch_load = loaded.predict_proba(X[:32])
    assert isinstance(batch_orig, np.ndarray) and batch_orig.shape == (32,)
    assert np.all((batch_orig > 0.0) & (batch_orig < 1.0))
    assert np.max(np.abs(batch_orig - batch_load)) < 1e-6

    scalar_orig = model.predict_proba(X[0])
    scalar_load = loaded.predict_proba(X[0])
    assert isinstance(scalar_orig, float)
    assert abs(scalar_orig - scalar_load) < 1e-6
    assert loaded.metadata == model.metadata
