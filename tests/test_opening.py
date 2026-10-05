from copy import deepcopy
import json
import math
import random

import pytest

from catan_engine.headless import make_env
from catan_engine.opening import (FEATURE_NAMES, OpeningPolicy, candidate_features,
                                 expected_gradient, load_model, probabilities,
                                 production_reward, score_gradient, train_production,
                                 write_model)
from catan_engine.rl import RandomPolicy


def observation(seed=3):
    env = make_env(domestic_trade=False)
    return env, env.reset(seed=seed)


def test_production_features_match_a_hand_calculated_site():
    view = {"layout": {"hexes": {
        "a": {"terrain": "forest", "number": 6, "vertices": ["v"]},
        "b": {"terrain": "hills", "number": 3, "vertices": ["v"]},
        "c": {"terrain": "fields", "number": 10, "vertices": ["v"]},
        "d": {"terrain": "mountains", "number": 8, "vertices": ["elsewhere"]}},
        "ports": [{"vertices": ["v"], "ratio": 2, "resource": "lumber"}]}}
    features = dict(zip(FEATURE_NAMES, candidate_features(view, "v")))
    assert features["brick_pips_div5"] == pytest.approx(2 / 5)
    assert features["lumber_pips_div5"] == 1
    assert features["grain_pips_div5"] == pytest.approx(3 / 5)
    assert features["ore_pips_div5"] == 0
    assert features["variety_div3"] == 1
    assert features["brick_lumber_min"] == pytest.approx(2 / 5)
    assert features["matching_resource_port"] == 1
    assert production_reward(tuple(features.values())) == pytest.approx(10 / 15)


def test_log_probability_gradient_matches_finite_differences():
    matrix = [(0.2, 0.8), (0.7, 0.1), (0.4, 0.5)]
    weights = [0.3, -0.4]
    probs = probabilities(matrix, weights)
    analytic = score_gradient(matrix, probs, 1)
    for column in range(2):
        plus, minus = weights.copy(), weights.copy()
        plus[column] += 1e-6
        minus[column] -= 1e-6
        numerical = (math.log(probabilities(matrix, plus)[1]) -
                     math.log(probabilities(matrix, minus)[1])) / 2e-6
        assert analytic[column] == pytest.approx(numerical, abs=1e-9)


def test_expected_reinforce_gradient_is_exact_and_baseline_invariant():
    matrix = [(1.0, 0.0), (0.0, 1.0), (0.3, 0.7)]
    rewards, weights = [0.9, 0.1, 0.6], [0.2, -0.1]
    probs = probabilities(matrix, weights)
    exact = expected_gradient(matrix, probs, rewards)
    for baseline in (0.0, 0.5, 100.0):
        sampled_expectation = [sum(p * (r - baseline) * score_gradient(matrix, probs, i)[j]
                                   for i, (p, r) in enumerate(zip(probs, rewards)))
                               for j in range(2)]
        assert sampled_expectation == pytest.approx(exact, abs=1e-12)
    for column in range(2):
        plus, minus = weights.copy(), weights.copy()
        plus[column] += 1e-6
        minus[column] -= 1e-6
        objective = lambda w: sum(p * r for p, r in zip(probabilities(matrix, w), rewards))
        assert exact[column] == pytest.approx((objective(plus) - objective(minus)) / 2e-6, abs=1e-9)


def test_softmax_is_stable_and_rejects_invalid_models():
    assert probabilities([(1.0,), (0.0,)], [10000.0]) == [1.0, 0.0]
    with pytest.raises(ValueError):
        probabilities([], [1.0])
    with pytest.raises(ValueError):
        probabilities([(1.0,)], [float("nan")])
    with pytest.raises(ValueError):
        OpeningPolicy(1, weights=[0.0])


def test_hidden_information_does_not_change_features_or_policy():
    env, obs = observation()
    before = deepcopy(obs)
    features = [candidate_features(obs["view"], a["vertex"]) for a in obs["action_templates"]]
    # Swap private card identities without changing the public hand count.
    from catan_engine.model import Resource
    env.game.players[1].resources[Resource.ORE] = 4
    first = env.observe()
    env.game.players[1].resources[Resource.ORE] = 0
    env.game.players[1].resources[Resource.WOOL] = 4
    env.game.development_deck.reverse()
    env.game.rng.random()
    second = env.observe()
    assert first == second
    assert features == [candidate_features(second["view"], a["vertex"])
                        for a in second["action_templates"]]
    policy = OpeningPolicy(9, weights=[0.4] * len(FEATURE_NAMES))
    chance = env.game.rng.getstate()
    assert policy.choose_action(obs) in obs["action_templates"]
    assert obs == before and env.game.rng.getstate() == chance


def test_only_first_settlement_is_learned_and_fallback_rng_is_separate():
    env, obs = observation(5)
    policy = OpeningPolicy(101, mode="pips")
    fallback = RandomPolicy(101, favor_building=True)
    action = policy.choose_action(obs)
    assert policy.decision is not None and action["type"] == "setup_settlement"
    obs = env.step(env.actor, action)["observation"]
    assert policy.choose_action(obs) == fallback.choose_action(obs)
    opponents = [RandomPolicy(10 + seat, favor_building=True) for seat in range(3)]
    while not (env.actor == 0 and obs["view"]["phase"] == "setup_settlement"):
        actor = env.actor
        selected = policy.choose_action(obs) if actor == 0 else opponents[actor].choose_action(obs)
        if actor == 0:
            assert selected == fallback.choose_action(obs)
        obs = env.step(actor, selected)["observation"]
    decision = policy.decision
    assert policy.choose_action(obs) == fallback.choose_action(obs)
    assert policy.decision is decision


def test_small_production_training_is_reproducible_and_improves():
    env, obs = observation()
    context = [candidate_features(obs["view"], a["vertex"]) for a in obs["action_templates"]]
    first = train_production([context], seed=7, samples=2048, batch_size=32, learning_rate=1.0)
    second = train_production([context], seed=7, samples=2048, batch_size=32, learning_rate=1.0)
    assert first == second
    rewards = [production_reward(row) for row in context]
    before = sum(rewards) / len(rewards)
    after = sum(p * r for p, r in zip(probabilities(context, first["weights"]), rewards))
    assert after > before + 0.1


def test_model_roundtrip_and_schema_validation(tmp_path):
    path = tmp_path / "model.json"
    weights = [0.1] * len(FEATURE_NAMES)
    write_model(path, weights, objective="production", metadata={"training_seed": 7})
    assert load_model(path)["weights"] == weights
    document = json.loads(path.read_text())
    document["feature_names"] = list(reversed(FEATURE_NAMES))
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="feature"):
        load_model(path)


def test_python_and_native_opening_candidates_match():
    pytest.importorskip("catan_engine._catan_native")
    envs = [make_env(backend=backend, domestic_trade=False) for backend in ("python", "rust")]
    observations = [env.reset(seed=11) for env in envs]
    policies = [[OpeningPolicy(20 + seat, mode="balanced") for seat in range(3)] for _ in envs]
    for _ in range(12):
        assert observations[0] == observations[1]
        selected = [policies[i][env.actor].choose_action(observations[i]) for i, env in enumerate(envs)]
        assert selected[0] == selected[1]
        observations = [env.step(env.actor, selected[i])["observation"] for i, env in enumerate(envs)]
