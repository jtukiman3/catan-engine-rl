"""Behavior parity against the real playable Python engine, not a toy kernel."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("catan_engine._catan_native", reason="optional Rust build; run scripts/build_native.py")

from catan_engine.engine import IllegalAction
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.rust_backend import RustSeafarersEnv


def differences(a, b, path=""):
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        if a.keys() != b.keys(): return [(path, list(a), list(b))]
        return [d for k in a for d in differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list):
        if len(a) != len(b): return [(path, len(a), len(b))]
        return [d for i, (x,y) in enumerate(zip(a,b)) for d in differences(x,y,f"{path}/{i}")]
    return [] if a == b else [(path,a,b)]


@pytest.mark.parametrize("players,turn_rule,seed", [(3,"paired",1),(4,"paired",7),(5,"paired",3),
                                                   (6,"paired",4),(5,"classic",5),(6,"classic",6)])
def test_complete_matches_match_observations_actions_rewards_and_private_history(players, turn_rule, seed):
    py = SeafarersEnv("base", players, 5000, turn_rule=turn_rule, fast=True)
    rs = RustSeafarersEnv("base", players, 5000, turn_rule=turn_rule)
    a, b = py.reset(seed=seed), rs.reset(seed=seed)
    policies = [RandomPolicy(seed*1009+p, favor_building=True) for p in range(players)]
    assert not differences(a,b)
    while py.actor is not None:
        actor = py.actor
        action = policies[actor].choose_action(a)
        expected = py.step(actor,action)
        actual = rs.step(actor,action)
        assert not differences(expected,actual), (seed,py.steps,action,differences(expected,actual)[:4])
        a = expected["observation"]
        if py.steps % 250 == 0 or py.terminated:
            for viewer in range(players):
                assert not differences(py.observe(viewer),rs.observe(viewer))
    assert py.terminated, f"fixture seed {seed} did not complete"
    assert rs.terminated and rs.game.winner == py.game.winner
    replay = rs.replay_record()
    assert RustSeafarersEnv.replay(replay).fingerprint() == rs.fingerprint()


def test_rejected_parameter_choices_do_not_change_native_state_randomness_history_or_replay():
    env = RustSeafarersEnv(max_steps=100)
    while env.game.phase.startswith("setup_"):
        env.step(env.actor,env.observe()["action_templates"][0])
    before = env.fingerprint(), deepcopy(env.history), deepcopy(env.trace)
    for action in ({"type":"roll","extra":True}, {"type":"maritime_trade","give":"ORE","get":"WOOL","count":True},
                   {"type":"build_route","edge":"missing","kind":"ROAD"}, {"type":"end_turn"}):
        with pytest.raises(IllegalAction): env.step(env.actor,action)
        assert (env.fingerprint(),env.history,env.trace) == before
    env.step(env.actor,{"type":"roll"})
    clone = RustSeafarersEnv.replay(env.replay_record())
    assert env.observe() == clone.observe()


@pytest.mark.parametrize("kwargs", [{"scenario":"new-shores"},{"cities_knights":True},
                                  {"players":2},{"players":True},{"max_steps":False},
                                  {"turn_rule":"classic","players":4},{"domestic_trade":1},
                                  {"target_score":True}])
def test_unsupported_or_invalid_configuration_is_explicit(kwargs):
    with pytest.raises(ValueError): RustSeafarersEnv(**kwargs)


def test_truncation_bootstrapping_and_rewards():
    env = RustSeafarersEnv(max_steps=1)
    actor = env.actor
    result = env.step(actor,env.observe()["action_templates"][0])
    assert result["truncated"] and not result["terminated"]
    assert result["observation"]["actor"] is None
    assert result["observation"]["scheduled_actor"] == actor
    assert result["observation"]["action_templates"]
    assert set(result["rewards"].values()) == {0.0}
    with pytest.raises(IllegalAction): env.step(actor,{"type":"roll"})


def test_native_replay_identifies_backend_and_detects_tampering():
    env = RustSeafarersEnv(max_steps=3, target_score=8, domestic_trade=False,
                          random_desert=True, random_start=True, friendly_robber=True)
    replay = env.replay_record()
    replay["fingerprint"] = "tampered"
    with pytest.raises(ValueError,match="diverged"): RustSeafarersEnv.replay(replay)
    replay.pop("engine")
    with pytest.raises(ValueError,match="schema or engine"): RustSeafarersEnv.replay(replay)


def test_random_options_follow_python_seed_and_choices():
    from catan_engine.seafarers import SeafarersGame
    from catan_engine.rust_backend import RustGame
    for seed in (0,1,9,2**80):
        py = SeafarersGame("base",4,seed=seed,random_start=True,random_desert=True,friendly_robber=True)
        rs = RustGame(py)
        for _ in range(100):
            actor = min(py.acting_players)
            assert py.view(actor) == rs.view(actor)
            actions=sorted(py._legal_actions(actor),key=lambda a:json.dumps(a,sort_keys=True))
            # All-resource parameterizations are exercised by the match fixtures.
            executable=[a for a in actions if a["type"] not in {"propose_trade","discard"}]
            if not executable: break
            action=executable[0]
            py.act(actor,deepcopy(action));rs.act(actor,action)


def test_import_rejects_malformed_rng_and_unsafe_board_indices():
    from catan_engine._catan_native import NativeGame
    from catan_engine.rust_backend import _initial_state
    from catan_engine.seafarers import SeafarersGame
    state = _initial_state(SeafarersGame("base",3,seed=1))
    state["rng"]["words"] = []
    with pytest.raises(ValueError,match="random state"): NativeGame(json.dumps(state))
    state = _initial_state(SeafarersGame("base",3,seed=1))
    state["board"]["edges"][0]["a"] = 999
    with pytest.raises(ValueError,match="edge"): NativeGame(json.dumps(state))
