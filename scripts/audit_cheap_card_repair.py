#!/usr/bin/env python3
"""Native replay and scored-feature audit of the frozen cheap-card study.

Monopoly cannot reveal each opponent's remaining hand size in advance. Compare
all features consumed by the heuristic, not unobservable opponent after-hands.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import experiment_cheap_card_repair as study


def main():
    root = study.DEFAULT
    protocol = study.verify(root)
    study.setup(root)
    import critic_rl
    import planning_lab as lab
    import search_rollout
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    from experiment_online_rl import state_hash
    count = actions = effects = hidden_checks = parity = 0
    hashes = {}
    for panel in ('primary', 'transfer'):
        for file in sorted((root/panel).glob('*.gz')):
            v = json.loads(gzip.decompress(file.read_bytes()))
            game = from_state(v['initial_state'])
            events = []
            for step, (seat, action) in enumerate(v['trace']):
                known = None
                if action.get('card') in ('MONOPOLY', 'YEAR_OF_PLENTY'):
                    obs = search_rollout.observe(game, seat, step, events)
                    known = Position.from_observation(obs).after(action).feature_values()
                if hidden_checks < 60 and seat == v['summary']['seat'] and game.phase == 'action' and step % 7 == 0:
                    obs = search_rollout.observe(game, seat, step, events)
                    state = json.loads(game.native.state())
                    changed = deepcopy(state)
                    changed['deck'].reverse()
                    changed['rng']['words'].reverse()
                    for other, player in enumerate(changed['players']):
                        if other != seat:
                            player['development'].reverse()
                            player['new_development'].reverse()
                    swapped = search_rollout.observe(from_state(changed), seat, step, events)
                    assert obs == swapped
                    for cfg in protocol['configs'].values():
                        with study.repair(cfg):
                            first, second = lab.menu(obs, cfg['menu']), lab.menu(swapped, cfg['menu'])
                            assert first == second
                            assert [lab.candidate_value(c, 10, 'own') for c in first] == [lab.candidate_value(c, 10, 'own') for c in second]
                    hidden_checks += 1
                apply(game, seat, action)
                if action['type'] == 'play_development':
                    events.append(dict(step=step+1, player=seat, action=action))
                if known is not None:
                    actual = Position.from_observation(search_rollout.observe(game, seat, step+1, events)).feature_values()
                    assert critic_rl.raw_features(known) == critic_rl.raw_features(actual), (file, step, action)
                    scorer = BuildPolicy(0)
                    expected_value = scorer.value(SimpleNamespace(feature_values=lambda:known, target=10))
                    actual_value = scorer.value(SimpleNamespace(feature_values=lambda:actual, target=10))
                    assert expected_value == actual_value
                    effects += 1
                actions += 1
            assert state_hash(game) == v['summary']['final_hash']
            assert game.winner == v['summary']['winner']
            hashes[str(file.relative_to(root))] = study.digest(file)
            count += 1
    assert count == protocol['expected_games']
    result = dict(exact_native_replays=count, actions=actions, exact_scored_resource_card_effects=effects,
                  hidden_deck_rng_swaps=hidden_checks, artifact_hashes=hashes,
                  audit_sha256=study.digest(Path(__file__)),
                  scope='Own/public scored features verified. Per-opponent Monopoly after-hand sizes are unknown and excluded; they do not enter this heuristic. No claim of perfect beliefs or win calibration.')
    study.write(root/'replays.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'artifact_hashes'}, indent=2))


if __name__ == '__main__':
    main()
