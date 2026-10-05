#!/usr/bin/env python3
"""Bounded real-engine collect/update/replay integration pilot; not strength."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import critic_rl as actor
import experiment_online_rl as engine
from experiment_online_rl import configure, digest, state_hash, write
import menu_rl
import repaired_action_features
import repaired_menu_rl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'work/representation-pilot-20261004'
METHODS = ('control', 'monopoly', 'commitment', 'both')
SCRIPTS = ('pilot_repaired_menu_rl.py', 'repaired_menu_rl.py', 'repaired_action_features.py',
           'menu_rl.py', 'critic_rl.py', 'online_rl.py', 'experiment_online_rl.py')


def config(method, weights):
    return dict(weights=list(weights), monopoly=method in ('monopoly', 'both'),
                commitment=method in ('commitment', 'both'))


def main():
    OUT.mkdir(exist_ok=False)
    shutil.copytree(ROOT / 'work/menu-rl-20261004/source/src', OUT / 'source/src',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (OUT / 'source/scripts').mkdir()
    for name in SCRIPTS:
        shutil.copy2(Path(__file__).parent / name, OUT / 'source/scripts' / name)
    configure(OUT / 'source')
    from catan_engine.graph_experiment import initial, observe, apply
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.placement_experiment import seed
    from catan_engine.tactical import BuildPolicy

    layouts = []
    seen = set()
    for path in (ROOT / 'work').glob('*/layouts.json'):
        data = json.loads(path.read_text())
        if isinstance(data, list):
            seen.update(row['fingerprint'] for row in data if isinstance(row, dict) and 'fingerprint' in row)
    for split, start, n in [('train', 171000000, 32), ('posttrain', 172000000, 3)]:
        for board in range(start, start + n):
            _, fingerprint = initial(board, 3)
            assert fingerprint not in seen, 'pilot layout overlap'
            seen.add(fingerprint)
            layouts.append(dict(split=split, board=board, fingerprint=fingerprint))
    write(OUT / 'layouts.json', layouts)
    protocol = dict(scope='Integration pilot only. No model selection or strength inference from these small samples.',
                    hypothesis='The two information repairs can independently participate in terminal-outcome PPO while keeping the A18 combo menu and initial exploration fixed.',
                    methods=METHODS, features=repaired_action_features.FEATURES,
                    training=dict(batches=4, batch_size=8, replicate=17, start=171000000,
                                  opponent='builder', baseline='prior own-arm mean terminal return, initially -1/3'),
                    posttrain=dict(boards=[172000000, 172000001, 172000002], seats=[0, 1, 2], games_per_arm=3),
                    rewards='Native terminal win +1, loss -1; no intermediate fabricated labels.',
                    checks='All games complete; reproduce every update and focal action; initial control parity with A18; all initial-arm traces equal; native final hashes match.',
                    source={str(p.relative_to(OUT)): digest(p) for p in sorted((OUT / 'source').rglob('*')) if p.is_file()},
                    layouts_hash=digest(OUT / 'layouts.json'))
    write(OUT / 'protocol.json', protocol)
    original = engine.make_policy
    engine.make_policy = repaired_menu_rl.make_policy
    jobs, updates = [], []
    try:
        for method in METHODS:
            weights, returns = [0.] * 23, []
            for batch in range(4):
                before = weights.copy()
                baseline = float(np.mean(returns)) if returns else -1 / 3
                decisions, rows = [], []
                cfg = config(method, before)
                for j in range(8):
                    board, seat = 171000000 + batch * 8 + j, j % 3
                    row, choices = engine.game_job((str(OUT / 'source'), str(OUT / method / f'batch-{batch}'),
                                                   board, seat, method, cfg, 'builder', None, True))
                    assert row['outcome'] == 'completed', row
                    rows.append(row)
                    jobs.append((row, cfg, method == 'control' and batch == 0))
                    decisions.extend({**d, 'advantage': row['reward'] - baseline} for d in choices)
                weights, steps = actor.update(before, decisions)
                assert all(np.isfinite(weights)) and len(weights) == 23
                if method in ('control', 'monopoly'):
                    assert weights[-1] == 0.
                returns.extend(r['reward'] for r in rows)
                saved = dict(method=method, batch=batch, before=before, after=weights,
                             baseline=baseline, games=rows, steps=steps)
                write(OUT / method / f'batch-{batch}' / 'update.json', saved)
                updates.append(saved)
                print(f'{method}: {batch + 1}/4 batches completed', flush=True)
            write(OUT / f'{method}.json', dict(features=repaired_action_features.FEATURES,
                                              configuration=config(method, weights), protocol_hash=digest(OUT / 'protocol.json')))
            for j in range(3):
                cfg = config(method, weights)
                row, _ = engine.game_job((str(OUT / 'source'), str(OUT / 'posttrain'),
                                          172000000+j, j, method, cfg, 'builder', None, True))
                assert row['outcome'] == 'completed', row
                jobs.append((row, cfg, False))
    finally:
        engine.make_policy = original

    counts = dict(games=0, updates=0, decisions=0, focal_actions=0, control_parity_actions=0,
                  initial_trace_pairs=0)
    for saved in updates:
        decisions = []
        for row in saved['games']:
            payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            assert row['reward'] == (1. if row['won'] else -1.)
            for d in payload['decisions']:
                np.testing.assert_allclose(actor.probabilities(d['x'], d['base'], saved['before']), d['old'], atol=1e-14, rtol=0)
                decisions.append({**d, 'advantage': row['reward'] - saved['baseline']})
        reproduced, _ = actor.update(saved['before'], decisions)
        np.testing.assert_allclose(reproduced, saved['after'], atol=1e-14, rtol=0)
        counts['updates'] += 1
        counts['decisions'] += len(decisions)

    traces = {}
    hand_value = BuildPolicy.value
    def forbidden(*a, **kw):
        raise AssertionError('hand value entered focal replay')
    BuildPolicy.value = forbidden
    try:
        for row, cfg, parity in jobs:
            assert digest(row['artifact']) == row['artifact_sha256']
            payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game, events = from_state(payload['initial_state']), []
            rng_seed = seed(row['board'], row['seat'], 'online-focal-v1')
            policy = repaired_menu_rl.make_policy(rng_seed, cfg, collect=True)
            old = menu_rl.make_policy(rng_seed, dict(method='combo', weights=cfg['weights'][:22]), collect=True) if parity else None
            for step, (seat, action) in enumerate(payload['trace']):
                if seat == row['seat'] and not game.phase.startswith('setup_'):
                    obs = observe(game, seat, step)
                    obs['view']['visible_events'] = deepcopy(events)
                    assert policy.choose_action(obs) == action
                    counts['focal_actions'] += 1
                    if old:
                        assert old.choose_action(obs) == action
                        counts['control_parity_actions'] += 1
                apply(game, seat, action)
                if action['type'] == 'play_development':
                    events.append(dict(step=step+1, player=seat, action=action))
            assert policy.decisions == payload['decisions']
            assert state_hash(game) == row['final_hash'] and game.winner == row['winner']
            if 171000000 <= row['board'] < 171000008:
                key = row['board'], row['seat']
                if key in traces:
                    assert payload['trace'] == traces[key]
                    counts['initial_trace_pairs'] += 1
                else:
                    traces[key] = payload['trace']
            counts['games'] += 1
    finally:
        BuildPolicy.value = hand_value
    for name, expected in protocol['source'].items():
        assert digest(OUT / name) == expected
    assert counts['games'] == 140 and counts['updates'] == 16 and counts['initial_trace_pairs'] == 24
    result = dict(scope=protocol['scope'], audit=counts,
                  conclusion='Native collect-update-freeze-deploy-replay loop verified for all four feature configurations. No strength conclusion; a larger preregistered training and evaluation study is still required.')
    write(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
