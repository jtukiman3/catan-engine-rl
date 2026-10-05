#!/usr/bin/env python3
"""Audit saved on-policy batches and hidden-state invariance without refitting."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

from experiment_online_rl import DEFAULT_OUTPUT, configure, digest, verify, write
from online_rl import make_policy, probabilities, update


def audit(root):
    protocol = verify(root)
    configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply, observe
    from catan_engine.placement_experiment import seed
    from catan_engine.features import Position
    from catan_engine.matched_plans import menu
    from online_rl import design
    counts = dict(training_games=0, decisions=0, batches=0, hidden_checks=0)
    max_error = 0.
    for replicate in protocol['training']['replicates']:
        returns = []
        for batch in range(protocol['training']['batches']):
            saved = json.loads((root/f'train-{replicate}/batch-{batch}/update.json').read_text())
            baseline = float(np.mean(returns)) if returns else -1/3
            assert baseline == saved['diagnostics']['baseline']
            decisions = []
            for row in saved['games']:
                assert row['outcome'] == 'completed'
                assert row['reward'] == (1. if row['winner'] == row['seat'] else -1.)
                assert digest(row['artifact']) == row['artifact_sha256']
                payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
                for d in payload['decisions']:
                    old = probabilities(d['x'], d['base'], saved['before'])
                    error = float(np.max(np.abs(old-d['old'])))
                    assert error < 1e-14
                    max_error = max(max_error, error)
                    assert 0 <= d['action'] < len(old) and old[d['action']] > 0
                    decisions.append({**d, 'advantage': row['reward']-baseline})
                returns.append(row['reward'])
                counts['training_games'] += 1
            recomputed, _ = update(saved['before'], decisions)
            np.testing.assert_allclose(recomputed, saved['after'], atol=1e-14, rtol=0)
            counts['decisions'] += len(decisions)
            counts['batches'] += 1

    # Replay real smoke prefixes; manipulate only hidden fields in a copy and
    # compare observations, menu tensors and sampled actions at actual choices.
    # These counterfactual copies are verification only, never training data.
    for path in sorted((root/'smoke').glob('*.json.gz'))[:3]:
        payload = json.loads(gzip.decompress(path.read_bytes()))
        game = from_state(payload['initial_state'])
        events, checked = [], 0
        for step, (actor, action) in enumerate(payload['trace']):
            if game.phase == 'action':
                obs = observe(game, actor, step)
                obs['view']['visible_events'] = deepcopy(events)
                candidates = menu(Position.from_observation(obs))
                if len(candidates) > 1:
                    state = json.loads(game.native.state())
                    state['deck'].reverse()
                    state['rng']['words'].reverse()
                    for seat, player in enumerate(state['players']):
                        if seat != actor:
                            # Reverse private identities while preserving hand counts.
                            resources = player['resources']
                            if isinstance(resources, list):
                                player['resources'] = resources[::-1]
                            else:
                                player['resources'] = dict(zip(resources, reversed(list(resources.values()))))
                            player['development'].reverse()
                            player['new_development'].reverse()
                    hidden = from_state(state)
                    other = observe(hidden, actor, step)
                    other['view']['visible_events'] = deepcopy(events)
                    assert obs == other
                    alternate = menu(Position.from_observation(other))
                    assert candidates == alternate
                    x, base = design(candidates)
                    xx, bb = design(alternate)
                    np.testing.assert_array_equal(x, xx)
                    np.testing.assert_array_equal(base, bb)
                    w = np.linspace(-.3, .3, x.shape[1])
                    a = make_policy(seed(step, actor), w, collect=True)
                    b = make_policy(seed(step, actor), w, collect=True)
                    assert a.choose_action(obs) == b.choose_action(other)
                    assert a.decisions == b.decisions
                    counts['hidden_checks'] += 1
                    checked += 1
            if checked >= 4:
                break
            apply(game, actor, action)
            if action['type'] == 'play_development':
                events.append(dict(step=step+1, player=actor, action=action))
    assert counts['hidden_checks'] == 12
    result = dict(counts=counts, max_old_probability_error=max_error,
                  updates_reproduced=True, hidden_invariance=True,
                  protocol_sha256=digest(root/'protocol.json'))
    write(root/'audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    audit(parser.parse_args().output.resolve())
