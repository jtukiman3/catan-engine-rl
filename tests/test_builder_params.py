import json

import pytest

from catan_engine import headless
from catan_engine.builder import BuildPolicy
from catan_engine.builder_features import Position
from catan_engine.builder_params import (BUNDLED, DEFAULT_WEIGHTS, WEIGHT_NAMES, WEIGHTS_DIR, ParamBuildPolicy,
                                         default_params, factory_for, load_weights, parse_weights, progress)


def comparable(row):
    return {k: v for k, v in row.items() if k not in ("seconds", "stats_seconds", "seats", "winner_policy")}


def observations(seed, players, board_seed, limit=400):
    env = headless.make_env("base", players, board_seed=board_seed)
    obs = env.reset(seed=seed)
    agents = [BuildPolicy(seed * 1009 + s) for s in range(players)]
    out = []
    while env.actor is not None and len(out) < limit:
        actor = env.actor
        out.append(obs)
        obs = env.step(actor, agents[actor].choose_action(obs))["observation"]
    return out


def test_default_weights_match_the_literals_in_build_policy():
    import inspect
    source = inspect.getsource(BuildPolicy.value)
    for name, literal in (("income", "8 *"), ("variety", "2 *"), ("expansion", ".08 *"), ("road", ".3 *"),
                          ("knight", ".7 *"), ("development", ".6 *"), ("hand", ".1 *"), ("discard", ".25 *"),
                          ("settlement", ".35 *")):
        assert literal in source, name
        assert DEFAULT_WEIGHTS[name] == float(literal.split()[0])
    assert DEFAULT_WEIGHTS["city"] == .25 and set(DEFAULT_WEIGHTS) == set(WEIGHT_NAMES)


@pytest.mark.parametrize("players,seed,board_seed", [(3, 5, 101), (4, 9, 202), (3, 12, None)])
def test_default_params_play_exactly_like_builder(players, seed, board_seed):
    for rotation in range(players):
        lineup = ["catan_engine.builder_params:default_params"] + ["builder"] * (players - 1)
        ours = headless.play_game(seed, lineup, rotation=rotation, players=players, board_seed=board_seed,
                                  keep_replay=True, stats=False)
        reference = headless.play_game(seed, ["builder"] * players, rotation=rotation, players=players,
                                       board_seed=board_seed, keep_replay=True, stats=False)
        assert ours["outcome"] == "completed"
        assert comparable(ours) == comparable(reference)


def test_values_are_bit_identical_on_real_positions_fixed_and_flat_phased():
    reference, fixed = BuildPolicy(1), default_params(1)
    flat = ParamBuildPolicy(1, DEFAULT_WEIGHTS, dict(DEFAULT_WEIGHTS))
    checked = 0
    for obs in observations(3, 4, 77)[::5]:
        position = Position.from_observation(obs)
        flat.active = {k: flat.early[k] + progress(position) * (flat.late[k] - flat.early[k]) for k in WEIGHT_NAMES}
        for action in obs["action_templates"][:6]:
            if action["type"] in ("discard", "choose_gold", "buy_development", "steal", "propose_trade",
                                  "reject_trade", "accept_trade"):
                continue
            try:
                after = position.after(action)
            except (ValueError, KeyError):
                continue
            assert fixed.value(after) == reference.value(after) == flat.value(after)
            checked += 1
    assert checked > 50


def test_flat_phased_schedule_plays_like_builder():
    flat = {"format": "builder-weights-v1", "progress": "lead-vp-v1",
            "early": DEFAULT_WEIGHTS, "late": DEFAULT_WEIGHTS}
    factory = factory_for(parse_weights(flat))
    env = headless.make_env("base", 3, board_seed=4)
    obs = env.reset(seed=4)
    ours = [factory(4 * 1009 + s) for s in range(3)]
    reference = [BuildPolicy(4 * 1009 + s) for s in range(3)]
    steps = 0
    while env.actor is not None:
        actor = env.actor
        action = ours[actor].choose_action(obs)
        assert action == reference[actor].choose_action(obs)
        obs = env.step(actor, action)["observation"]
        steps += 1
    assert env.terminated and steps > 100


def test_progress_uses_public_scores_and_own_cards_only():
    seen = set()
    for obs in observations(21, 3, 31, limit=2000):
        position = Position.from_observation(obs)
        scores = position.scores()
        expected = min(1.0, max(0.0, (max(scores) - 2) / (position.target - 3)))
        assert progress(position) == expected
        if obs["view"]["phase"].startswith("setup"):
            assert progress(position) == 0.0
        seen.add(round(progress(position), 3))
        # Opponents' hidden VP cards never enter: their scores come from the board and awards only.
        hidden = [p for p in range(3) if p != position.seat]
        for p in hidden:
            assert scores[p] == sum((1 if b.kind.name == "SETTLEMENT" else 2) for b in position.board.buildings.values()
                                    if b.owner == p) + 2 * (position.route_owner == p) + 2 * (position.army_owner == p)
    assert 0.0 in seen and max(seen) > 0.5


def test_phased_weights_interpolate_per_decision():
    early = dict(DEFAULT_WEIGHTS)
    late = {k: 2 * v for k, v in DEFAULT_WEIGHTS.items()}
    policy = ParamBuildPolicy(0, early, late)
    for obs in observations(8, 3, 12)[::40]:
        policy.choose_action(obs)
        p = progress(Position.from_observation(obs))
        assert policy.last_progress == p
        # Optional weights (port) are filled with 0 and interpolate like the others.
        assert policy.active == {**{k: early[k] + p * (late[k] - early[k]) for k in WEIGHT_NAMES}, "port": 0.0}


def test_weights_validation():
    good = {"format": "builder-weights-v1", "weights": DEFAULT_WEIGHTS}
    assert parse_weights(good)["late"] is None
    with pytest.raises(ValueError):
        parse_weights({**good, "format": "x"})
    with pytest.raises(ValueError):
        parse_weights({"format": "builder-weights-v1", "weights": {**DEFAULT_WEIGHTS, "extra": 1}})
    with pytest.raises(ValueError):
        parse_weights({"format": "builder-weights-v1", "weights": {**DEFAULT_WEIGHTS, "hand": -1}})
    with pytest.raises(ValueError):
        parse_weights({"format": "builder-weights-v1", "weights": {**DEFAULT_WEIGHTS, "hand": float("nan")}})
    with pytest.raises(ValueError):
        parse_weights({"format": "builder-weights-v1", "early": DEFAULT_WEIGHTS, "late": DEFAULT_WEIGHTS})
    with pytest.raises(ValueError):
        parse_weights({**good, "early": DEFAULT_WEIGHTS, "late": DEFAULT_WEIGHTS, "progress": "lead-vp-v1"})


def test_bundled_checkpoints_load_and_play():
    import catan_engine.builder_params as module
    for name, filename in BUNDLED.items():
        data = load_weights(WEIGHTS_DIR / filename)
        assert data["early"] and json.loads((WEIGHTS_DIR / filename).read_text())["format"] == "builder-weights-v1"
        policy = getattr(module, name)(1)
        assert isinstance(policy, ParamBuildPolicy)
    row = headless.play_game(2, ["catan_engine.builder_params:prior_3p", "builder", "builder"], players=3,
                             board_seed=3, stats=False)
    assert row["outcome"] == "completed"
