"""The 5–6 player rules must survive every policy/replay/training boundary."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from catan_engine.benchmark import check_invariants, run_episode, source_fingerprints
from catan_engine.dataset import transitions
from catan_engine.engine import IllegalAction
from catan_engine.headless import describe, env_from_snapshot, make_env, play_game, position_json
from catan_engine.jev import JevPolicy, decision_state
from catan_engine.model import Resource
from catan_engine.recording import recover_replay
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import CLASSIC_BUILD_ACTIONS
from catan_engine.seafarers_snapshot import export_snapshot
from test_jev import FakeTransport


class PassingPolicy(RandomPolicy):
    """Exercise many real handoffs, with seeded valid choices for pending phases."""
    def choose_action(self, observation):
        for action in observation['action_templates']:
            if action['type'] == 'end_turn' or action['type'].startswith('setup_'):
                return deepcopy(action)
        return super().choose_action(observation)


def advance_to_special(env):
    policy = PassingPolicy(17)
    for _ in range(100):
        if env.game.special_turn and env.game.phase == 'action':
            return env.observe()
        env.step(env.actor, policy.choose_action(env.observe()))
    raise AssertionError('no special turn reached')


@pytest.mark.parametrize('scenario', ['base', 'new-shores', 'four-islands', 'fog-islands', 'through-the-desert'])
@pytest.mark.parametrize('count', [5, 6])
@pytest.mark.parametrize('rule', ['paired', 'classic'])
def test_extended_policy_rollouts_safe_fast_and_replay(scenario, count, rule):
    safe = SeafarersEnv(scenario, count, 70, turn_rule=rule, cities_knights=count == 5)
    fast = make_env(scenario, count, max_steps=70, turn_rule=rule, cities_knights=count == 5)
    assert safe.reset(seed=17) == fast.reset(seed=17)
    policy = PassingPolicy(23)
    special_seen = set()
    frozen = []
    while safe.actor is not None:
        observation = safe.observe()
        assert fast.observe() == observation
        view = observation['view']
        assert view['options']['turn_rule'] == rule and view['supply']['resources'] == 24
        assert len(view['players']) == count and view['turn_order'] == list(range(count))
        assert 'rng' not in json.dumps(observation) and 'fog_truth' not in json.dumps(observation)
        assert all('resources' not in p and 'progress_cards' not in p for p in view['players'])
        if safe.game.special_turn and safe.game.phase == 'action':
            special_seen.add(safe.actor)
            kinds = {a['type'] for a in observation['action_templates']}
            assert not kinds & {'roll', 'propose_trade'}
            if rule == 'classic':
                assert kinds <= CLASSIC_BUILD_ACTIONS
            projected = decision_state(observation)
            for key in ('paired_turn', 'special_build', 'turn_order', 'acting_players', 'options', 'supply'):
                assert projected[key] == view[key]
            assert projected['current_player'] == safe.actor
        action = policy.choose_action(observation)
        result = safe.step(safe.actor, action)
        faster = fast.step(fast.actor, action)
        assert result == faster
        assert result['rewards'] == {p: 0 for p in range(count)}
        check_invariants(fast)
        frozen.append((faster, json.dumps(faster, sort_keys=True)))
    assert special_seen
    assert safe.truncated and safe.scheduled_actor == fast.scheduled_actor
    assert all(json.dumps(result, sort_keys=True) == original for result, original in frozen)
    assert safe.history == fast.history and safe.fingerprint() == fast.fingerprint()
    record = json.loads(json.dumps(safe.replay_record()))
    assert record['turn_rule'] == rule
    assert SeafarersEnv.replay(record, fast=True).fingerprint() == safe.fingerprint()
    assert safe.reset(seed=17) == fast.reset(seed=17)
    assert safe.game.turn_rule == rule


@pytest.mark.parametrize('rule', ['paired', 'classic'])
def test_special_action_mask_and_rejection_do_not_mutate_episode(rule):
    env = SeafarersEnv('base', 6, turn_rule=rule)
    advance_to_special(env)
    actor = env.actor
    env.game.players[actor].resources[Resource.BRICK] += 4
    env.game.bank[Resource.BRICK] -= 4
    observation = env.observe()
    bank = [a for a in observation['action_templates'] if a['type'] == 'maritime_trade']
    assert bool(bank) == (rule == 'paired')
    assert all(env.observe(p)['action_templates'] == [] for p in range(6) if p != actor)
    before = env.fingerprint(), deepcopy(env.trace), deepcopy(env.history)
    forbidden = [{'type':'roll'}, {'type':'propose_trade','to':0,'give':{'BRICK':1},'receive':{'ORE':1}}]
    if rule == 'classic':
        forbidden.append({'type':'maritime_trade','give':'BRICK','get':'ORE','ratio':4})
    for action in forbidden:
        with pytest.raises(IllegalAction):
            env.step(actor, action)
        assert (env.fingerprint(), env.trace, env.history) == before
    if bank:
        env.step(actor, bank[0])
        check_invariants(env)
    # Truncation immediately after a handoff retains the next actor's action
    # mask for value bootstrapping but does not permit another step.
    env.max_steps = env.steps + 1
    result = env.step(env.actor, {'type':'end_turn'})
    assert result['truncated'] and not result['terminated'] and env.actor is None
    assert env.scheduled_actor == (1 if rule == 'paired' else 2)
    assert env.observe()['action_templates']
    with pytest.raises(IllegalAction, match='ended'):
        env.step(env.scheduled_actor, env.observe()['action_templates'][0])


def test_pending_recipient_is_distinct_from_normal_and_special_turn_owner():
    env = SeafarersEnv('base', 6)
    policy = PassingPolicy(0)
    while env.game.phase != 'action':
        env.step(env.actor, policy.choose_action(env.observe()))
    env.game.players[0].resources[Resource.BRICK] += 1
    env.game.bank[Resource.BRICK] -= 1
    env.step(0, {'type':'propose_trade','to':5,'give':{'BRICK':1},'receive':{'ORE':1}})
    obs = env.observe()
    assert obs['actor'] == obs['scheduled_actor'] == 5
    assert obs['view']['current_player'] == obs['view']['paired_turn']['normal_player'] == 0
    assert not obs['view']['paired_turn']['is_special']
    assert decision_state(obs)['acting_players'] == [5]
    assert env.observe(0)['action_templates'] == []
    env.step(5, {'type':'reject_trade','id':env.game.pending_trade['id']})
    assert env.actor == 0


@pytest.mark.parametrize('rule', ['paired', 'classic'])
@pytest.mark.parametrize('ck', [False, True])
def test_extended_dataset_handoffs_visibility_and_journal_recovery(tmp_path, rule, ck):
    directory = tmp_path / 'session'
    summary, replay = run_episode('fog-islands', 6, 17, 45, [PassingPolicy]*6,
                                  session_dir=directory, cities_knights=ck, turn_rule=rule)
    assert summary['error'] is None and summary['turn_rule'] == rule
    manifest = json.loads((directory/'manifest.json').read_text())
    assert manifest['turn_rule'] == rule and 'seafarers_extended_maps.py' in manifest['source_fingerprints']
    assert recover_replay(directory) == replay
    rows = list(transitions(directory, visibility='player'))
    raw = list(transitions(directory, visibility='omniscient'))
    assert len(rows) == len(raw) == 45
    ends = [r for r in rows if r['action']['type'] == 'end_turn']
    assert ends and ends[0]['player'] == 0
    assert ends[0]['next_actor'] == (3 if rule == 'paired' else 1)
    for row, full in zip(rows, raw):
        assert row['next_observation']['view']['you']['id'] == row['player']
        assert row['next_observation']['scheduled_actor'] == row['next_actor']
        if row['next_actor'] != row['player']:
            assert row['next_observation']['action_templates'] == []
        assert len(row['rewards']) == 6
        assert 'fog_truth' not in json.dumps(row) and 'python_random_state' not in json.dumps(row)
        assert not {'research_state', 'seed'} & row.keys()
        assert full['research_state']['game']['turn_rule'] == rule
        assert 'fog_truth' in full['research_state']['game']
    assert rows[-1]['truncated'] and rows[-1]['bootstrap_allowed'] and not rows[-1]['terminated']
    # Crash recovery uses the manifest even without a final summary/fingerprint.
    (directory/'summary.json').unlink()
    (directory/'replay.json').unlink()
    assert recover_replay(directory) == replay


@pytest.mark.parametrize('rule', ['paired', 'classic'])
def test_headless_inspection_and_policy_adapter_retain_special_state(rule):
    env = make_env('fog-islands', 6, turn_rule=rule)
    advance_to_special(env)
    position = position_json(env, viewer=5)
    assert position['turn_rule'] == rule and position['special_turn']
    assert position['normal_turn_player'] == 0 and position['current_player'] == env.actor
    assert 'seed' not in position and 'fog_truth' not in position
    assert f'turn rule {rule}' in describe(env, viewer=5) and 'special yes' in describe(env, viewer=5)
    restored = env_from_snapshot(export_snapshot(env.game))
    assert restored.turn_rule == restored.game.turn_rule == rule
    assert restored.observe()['view']['options']['turn_rule'] == rule
    # The real adapter chooses an engine-legal action using a local fake provider.
    observation = env.observe()
    policy = JevPolicy(FakeTransport())
    env.step(env.actor, policy.choose_action(observation))


@pytest.mark.parametrize('module', ['headless', 'benchmark'])
def test_classic_cli_records_rule_and_six_seats(tmp_path, module):
    output = tmp_path/'run'
    common = ['--scenario','base','--players','6','--turn-rule','classic','--seeds','17',
              '--max-steps','30','--output',str(output)]
    arguments = (['run',*common,'--policies','weighted','--workers','1','--save-replays']
                 if module == 'headless' else common)
    result = subprocess.run([sys.executable,'-m',f'catan_engine.{module}',*arguments],
                            capture_output=True,text=True,timeout=40,
                            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1]/'src')})
    assert result.returncode == 0, result.stderr
    summary = json.loads((output/'summary.json').read_text())
    if module == 'headless':
        assert summary['args']['turn_rule'] == 'classic' and summary['overall']['errors'] == 0
        records = list((output/'replays').glob('*.json'))
    else:
        assert all(row['turn_rule'] == 'classic' and row['error'] is None for row in summary['episodes'])
        records = list(output.glob('seed-*-seat-*.json'))
    assert records
    for record in records:
        replay = json.loads(record.read_text())
        assert replay['players'] == 6 and replay['turn_rule'] == 'classic'
        SeafarersEnv.replay(replay, fast=True)


def test_legacy_paired_replays_and_invalid_configuration():
    env = SeafarersEnv('base', 5, 50)
    advance_to_special(env)
    legacy = env.replay_record()
    legacy.pop('turn_rule')
    assert SeafarersEnv.replay(legacy).fingerprint() == env.fingerprint()
    for options in ({'players':4,'turn_rule':'classic'}, {'players':6,'turn_rule':'invalid'},
                    {'scenario':'oceania','players':6}):
        with pytest.raises(ValueError):
            make_env(**options)
    assert 'seafarers_extended_maps.py' in source_fingerprints()


@pytest.mark.parametrize('rule', ['paired', 'classic'])
def test_discovery_gold_is_a_parameterized_special_turn_decision(rule):
    from test_extended_seafarers import _special_ship_fixture
    env = SeafarersEnv('fog-islands', 6, turn_rule=rule)
    env.game, target, edge = _special_ship_fixture(rule)
    actor = env.actor
    env.step(actor, {'type':'build_route','edge':edge,'kind':'SHIP'})
    observation = env.observe()
    assert observation['view']['phase'] == 'choose_gold'
    assert target in env.game.discovered_fog and env.game.special_turn
    limits = observation['parameters']['choose_gold']
    assert limits['total'] == env.game.pending_gold[actor]
    assert limits['maximum'] == observation['view']['bank']
    before = env.fingerprint()
    choice = observation['action_templates'][0]
    with pytest.raises(IllegalAction):
        env.step(actor, {**choice,'resources':[]})
    assert env.fingerprint() == before
    env.step(actor, {**choice,'resources':['ORE']*limits['total']})
    assert env.game.phase == 'action' and env.actor == actor and env.game.special_turn
    check_invariants(env)
