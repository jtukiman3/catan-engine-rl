from copy import deepcopy
import json

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Resource
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import SeafarersGame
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


def paired_rollout(scenario, seed, max_steps, *, players=3, cities_knights=False, **options):
    """Run safe and fast envs side by side with identical policies and compare every step."""
    envs = [SeafarersEnv(scenario, players, max_steps, cities_knights=cities_knights, **options),
            SeafarersEnv(scenario, players, max_steps, cities_knights=cities_knights, fast=True, **options)]
    observations = [env.reset(seed=seed) for env in envs]
    policies = [[RandomPolicy(seed * 1009 + s, favor_building=True) for s in range(players)] for _ in envs]
    fast_results, frozen = [], []
    while envs[0].actor is not None:
        actor = envs[0].actor
        assert envs[1].actor == actor
        results = []
        for i, env in enumerate(envs):
            results.append(env.step(actor, policies[i][actor].choose_action(observations[i])))
            observations[i] = results[-1]["observation"]
        assert results[0] == results[1]
        # Keep fast-mode results alive: later in-place steps must not mutate them.
        fast_results.append(results[1])
        frozen.append(json.dumps(results[1], sort_keys=True))
    assert envs[1].actor is None
    assert [json.dumps(r, sort_keys=True) for r in fast_results] == frozen
    assert envs[0].trace == envs[1].trace and envs[0].history == envs[1].history
    assert envs[0].fingerprint() == envs[1].fingerprint()
    assert envs[0].replay_record() == envs[1].replay_record()
    return envs[1]


@pytest.mark.parametrize("scenario,seed,steps,players,ck", [
    ("base", 1, 600, 3, False), ("base", 2, 600, 4, False),
    ("new-shores", 1, 450, 3, False), ("fog-islands", 3, 400, 3, False),
    ("base", 1, 500, 3, True), ("new-shores", 2, 400, 4, True),
])
def test_fast_mode_matches_transactional_mode(scenario, seed, steps, players, ck):
    env = paired_rollout(scenario, seed, steps, players=players, cities_knights=ck)
    assert env.steps == steps or env.terminated


def test_fast_mode_full_game_matches_and_replays():
    env = paired_rollout("base", 3, 5000)
    assert env.terminated and env.game.winner is not None
    assert SeafarersEnv.replay(env.replay_record(), fast=True).fingerprint() == env.fingerprint()


def test_fast_mode_failure_after_validation_poisons_env(monkeypatch):
    from catan_engine.rl import EnvFailed
    env = SeafarersEnv("base", 3, fast=True)
    observation = env.reset(seed=1)
    policy = RandomPolicy(0, favor_building=True)
    for _ in range(3):
        observation = env.step(env.actor, policy.choose_action(observation))["observation"]
    prefix = env.replay_record()
    # A template mismatch is rejected before mutation and keeps the env usable.
    with pytest.raises(IllegalAction):
        env.step(env.actor, {"type": "setup_settlement", "vertex": "invalid"})
    assert env.failed is None
    action = policy.choose_action(observation)

    def partial_act(player, submitted):
        env.game.players[player].resources[Resource.ORE] += 1
        raise IllegalAction("handler rejected after partial mutation")

    monkeypatch.setattr(env.game, "act", partial_act)
    with pytest.raises(IllegalAction, match="partial mutation"):
        env.step(env.actor, action)
    assert env.failed and "partial mutation" in env.failed
    for call in (lambda: env.step(env.actor, action), env.observe):
        with pytest.raises(EnvFailed, match="reset"):
            call()
    # The record covers only applied decisions and its fingerprint is rebuilt
    # from them, so it still replays even though live state is corrupt.
    assert env.replay_record() == prefix
    SeafarersEnv.replay(env.replay_record())
    env.reset(seed=1)
    assert env.failed is None and env.observe()["action_templates"]


def test_safe_mode_rolls_back_the_same_partial_failure(monkeypatch):
    env = SeafarersEnv("base", 3)
    observation = env.reset(seed=1)
    before = env.fingerprint()
    original = SeafarersGame.act

    def partial_act(game, player, submitted):
        game.players[player].resources[Resource.ORE] += 1
        raise IllegalAction("handler rejected after partial mutation")

    monkeypatch.setattr(SeafarersGame, "act", partial_act)
    with pytest.raises(IllegalAction):
        env.step(0, observation["action_templates"][0])
    monkeypatch.setattr(SeafarersGame, "act", original)
    assert env.fingerprint() == before and env.failed is None
    env.step(0, observation["action_templates"][0])


def play_out(env, seed, *, favor_building=True):
    observation = env.reset(seed=seed)
    policies = [RandomPolicy(seed * 1009 + s, favor_building=favor_building) for s in range(env.players)]
    templates = []
    while env.actor is not None:
        templates.extend(observation["action_templates"])
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    return templates


def test_target_score_ends_game_early_and_replays():
    env = SeafarersEnv("base", 3, 5000, target_score=5, fast=True)
    play_out(env, 4)
    assert env.terminated and env.game.target_score == 5
    assert 5 <= env.game._score(env.game.winner, reveal_vp=True) < 10
    record = json.loads(json.dumps(env.replay_record()))
    assert record["target_score"] == 5
    replayed = SeafarersEnv.replay(record)
    assert replayed.game.target_score == 5 and replayed.terminated
    # Without the field the default target applies, so the record diverges.
    legacy = {k: v for k, v in record.items() if k != "target_score"}
    with pytest.raises(ValueError, match="diverged"):
        SeafarersEnv.replay(legacy)
    env.reset(seed=9)
    assert env.game.target_score == 5


@pytest.mark.parametrize("value", [4, 31, "10", 10.0, True])
def test_target_score_is_validated(value):
    with pytest.raises(ValueError, match="target_score"):
        SeafarersEnv("base", 3, target_score=value)


def test_default_records_are_unchanged_and_legacy_records_replay():
    env = SeafarersEnv("base", 3, 80)
    rollout(env, 80)
    record = env.replay_record()
    assert set(record) == {"schema_version", "scenario", "players", "seed", "max_steps",
                           "cities_knights", "decisions", "fingerprint"}
    legacy = {k: v for k, v in record.items() if k != "cities_knights"} | {"schema_version": 1}
    assert SeafarersEnv.replay(legacy).fingerprint() == env.fingerprint()


def test_domestic_trade_can_be_disabled_and_replay_honors_it():
    for seed in (1, 2, 3):
        env = SeafarersEnv("base", 3, 400, domestic_trade=False, fast=True)
        templates = play_out(env, seed, favor_building=False)
        assert templates and all(t["type"] != "propose_trade" for t in templates)
        assert all(d["action"]["type"] not in {"propose_trade", "accept_trade", "reject_trade"}
                   for d in env.trace)
    env = SeafarersEnv("base", 3, domestic_trade=False, fast=True)
    env.reset(seed=0)
    env.game.phase, env.game.acting_players = "action", [0]
    env.game.players[0].resources[Resource.BRICK] = 1
    observation = env.observe()
    assert "propose_trade" not in observation["parameters"]
    before = env.fingerprint()
    with pytest.raises(IllegalAction, match="domestic trade"):
        env.step(0, {"type": "propose_trade", "to": "all", "give": {"BRICK": 1}, "receive": {"WOOL": 1}})
    assert env.fingerprint() == before and env.failed is None
    env = SeafarersEnv("base", 3, 60, domestic_trade=False)
    rollout(env, 60)
    record = env.replay_record()
    assert record["domestic_trade"] is False
    replayed = SeafarersEnv.replay(record)
    assert replayed.domestic_trade is False and replayed.fingerprint() == env.fingerprint()


@pytest.mark.parametrize("option", [{"domestic_trade": 0}, {"fast": 1}])
def test_boolean_options_are_validated(option):
    with pytest.raises(ValueError):
        SeafarersEnv("base", 3, **option)
