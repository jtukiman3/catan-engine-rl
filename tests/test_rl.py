from copy import deepcopy
import json

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Resource
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.benchmark import run_episode


def rollout(env, steps):
    policies = [RandomPolicy(i, favor_building=True) for i in range(env.players)]
    for _ in range(steps):
        if env.actor is None:
            break
        obs = env.observe()
        env.step(env.actor, policies[env.actor].choose_action(obs))


@pytest.mark.parametrize("scenario", ["base", "new-shores", "four-islands", "through-the-desert", "oceania", "fog-islands"])
def test_seeded_rollout_json_replay_and_truncation(scenario):
    env = SeafarersEnv(scenario, 3, max_steps=45)
    env.reset(seed=17)
    rollout(env, 45)
    assert env.truncated and not env.terminated
    record = json.loads(json.dumps(env.replay_record()))
    replayed = SeafarersEnv.replay(record)
    assert replayed.fingerprint() == env.fingerprint()
    with pytest.raises(IllegalAction, match="ended"):
        env.step(0, {"type": "roll"})
    env.reset(seed=17)
    assert env.steps == 0 and not env.truncated


def test_invalid_action_and_wrong_actor_leave_state_and_chance_unchanged():
    env = SeafarersEnv()
    before = env.fingerprint()
    with pytest.raises(IllegalAction):
        env.step(1, env.observe()["action_templates"][0])
    with pytest.raises(IllegalAction):
        env.step(0, {"type": "setup_settlement", "vertex": "invalid"})
    assert env.fingerprint() == before
    assert env.trace == []


def test_parameter_validation_is_atomic_and_discard_selects_pending_actor():
    env = SeafarersEnv()
    env.game.phase = "discard"
    env.game.acting_players = [2, 1]
    env.game.pending_discards = {1, 2}
    for pid in [1, 2]:
        env.game.players[pid].resources[Resource.ORE] = 8
    assert env.actor == 1
    before = env.fingerprint()
    with pytest.raises(IllegalAction):
        env.step(1, {"type": "discard", "count": 4, "resources": {"ORE": 9}})
    assert env.fingerprint() == before
    action = RandomPolicy(0).choose_action(env.observe())
    result = env.step(1, action)
    assert env.actor == 2
    assert result["rewards"] == {0: 0, 1: 0, 2: 0}


def test_observation_is_detached_and_has_no_opponent_hands_or_fog_truth():
    env = SeafarersEnv("fog-islands")
    observation = env.observe()
    assert "fog_truth" not in json.dumps(observation)
    for player in observation["view"]["players"]:
        assert "resources" not in player and "development_cards" not in player
    observation["view"]["you"]["resources"]["ORE"] = 500
    observation["action_templates"][0]["vertex"] = "invalid"
    assert env.observe()["view"]["you"]["resources"]["ORE"] == 0
    assert env.observe(1)["action_templates"] == []


def test_policy_does_not_mutate_observation_and_uses_independent_rng():
    env = SeafarersEnv()
    observation = env.observe()
    before = deepcopy(observation)
    chance = env.game.rng.getstate()
    policy = RandomPolicy(0)
    for _ in range(10):
        policy.choose_action(observation)
    assert observation == before
    assert env.game.rng.getstate() == chance


def test_terminal_rewards_and_no_reward_for_truncation():
    env = SeafarersEnv(max_steps=1)
    result = env.step(0, env.observe()["action_templates"][0])
    assert result["truncated"] and result["rewards"] == {0: 0, 1: 0, 2: 0}
    env.reset(seed=0)
    env.game.players[0].island_points = env.game.target_score
    result = env.step(0, env.observe()["action_templates"][0])
    assert result["terminated"] and not result["truncated"]
    assert result["rewards"] == {0: 1, 1: -1, 2: -1}


def test_benchmark_failure_is_explicit_and_successful_prefix_replays(tmp_path):
    class InvalidPolicy:
        def __init__(self, seed): pass
        def choose_action(self, observation): return {"type": "illegal"}
    summary, record = run_episode("new-shores", 3, 0, 20, [InvalidPolicy] * 3,
                                 session_dir=tmp_path / "session")
    assert summary["error"]["type"] == "IllegalAction"
    assert summary["steps"] == 0 and summary["winner"] is None
    SeafarersEnv.replay(record)


def test_fingerprint_covers_hidden_deck_and_replay_detects_tampering():
    env = SeafarersEnv()
    before = env.fingerprint()
    deck = env.game.development_deck
    other = next(i for i, card in enumerate(deck) if card != deck[0])
    deck[0], deck[other] = deck[other], deck[0]
    assert env.fingerprint() != before
    env.reset(seed=0)
    rollout(env, 2)
    record = env.replay_record()
    record["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="diverged"):
        SeafarersEnv.replay(record)


def test_everyone_trade_schedules_remaining_recipients():
    env = SeafarersEnv()
    env.game.phase = "action"
    env.game.current_player = 0
    env.game.acting_players = [0]
    env.game.players[0].resources[Resource.BRICK] = 1
    env.game.players[2].resources[Resource.WOOL] = 1
    assert {"type": "propose_trade", "to": "all"} in env.observe()["action_templates"]
    env.step(0, {"type": "propose_trade", "to": "all", "give": {"BRICK": 1}, "receive": {"WOOL": 1}})
    tid = env.game.pending_trade["id"]
    assert env.actor == 1
    env.step(1, {"type": "reject_trade", "id": tid})
    assert env.actor == 2
    env.step(2, {"type": "accept_trade", "id": tid})
    assert env.actor == 0 and env.game.pending_trade is None
