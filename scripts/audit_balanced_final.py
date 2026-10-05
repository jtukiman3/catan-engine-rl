#!/usr/bin/env python3
"""Replay final A19 actors and last-batch frozen self-play rivals."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import balanced_menu_rl as policy
from experiment_balanced_rl import METHODS, REPLICATES, arms, config, configure, digest, state_hash, verify, write


def main(root):
    p = verify(root)
    configure(root / 'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe, apply
    from catan_engine.placement_experiment import seed
    from catan_engine.tactical import BuildPolicy
    jobs = []
    for method in METHODS:
        for replicate in REPLICATES:
            saved = json.loads((root / f'{method}-{replicate}' / f"batch-{p['training']['batches']-1}" / 'update.json').read_text())
            cfg = dict(balanced=method.startswith('balanced'), weights=saved['before'])
            jobs.append((saved['games'][0], cfg, method.endswith('selfplay'), True))
    primary = json.loads((root / 'primary.json').read_text())
    for arm in arms():
        jobs.append((next(r for r in primary if r['arm'] == arm), config(root, arm), False, False))
    counts = dict(games=0, focal_actions=0, rival_actions=0, training_decisions=0,
                  frozen_rival_games=0, final_models=12, initial_controls=2)
    original = BuildPolicy.value
    def forbidden(*a, **kw):
        raise AssertionError('handcrafted score entered audited learned actor')
    BuildPolicy.value = forbidden
    try:
        for row, cfg, selfplay, collected in jobs:
            assert digest(row['artifact']) == row['artifact_sha256']
            payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game, events = from_state(payload['initial_state']), []
            focal = row['seat']
            agents = {focal: policy.make_policy(seed(row['board'], focal, 'online-focal-v1'), cfg, collect=collected)}
            if selfplay:
                agents.update({s: policy.make_policy(seed(row['board'], s, 'online-rival-v1'), cfg)
                               for s in range(3) if s != focal})
                counts['frozen_rival_games'] += 1
            for step, (seat, action) in enumerate(payload['trace']):
                if seat in agents and not game.phase.startswith('setup_'):
                    obs = observe(game, seat, step)
                    obs['view']['visible_events'] = deepcopy(events)
                    assert agents[seat].choose_action(obs) == action
                    counts['focal_actions' if seat == focal else 'rival_actions'] += 1
                apply(game, seat, action)
                if action['type'] == 'play_development':
                    events.append(dict(step=step+1, player=seat, action=action))
            assert agents[focal].decisions == payload['decisions']
            assert state_hash(game) == row['final_hash'] and game.winner == row['winner']
            counts['training_decisions'] += len(agents[focal].decisions)
            counts['games'] += 1
    finally:
        BuildPolicy.value = original
    assert counts['games'] == 26 and counts['frozen_rival_games'] == 6
    write(root / 'final-policy-audit.json', counts)
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
