#!/usr/bin/env python3
"""Native checks for two representation repairs; no fitted strength estimate."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

from experiment_online_rl import configure, write
import critic_rl
import menu_rl
import repaired_action_features as repair

ROOT = Path(__file__).resolve().parents[1]


def main():
    root = ROOT / 'work/menu-rl-20261004'
    configure(root / 'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe, apply
    from catan_engine.features import Position
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.rust_backend import RustGame
    from catan_engine.tactical import BuildPolicy

    counts = dict(menus=0, candidates=0, unchanged_control_vectors=0,
                  commitment_pairs=0, native_monopoly_effects=0,
                  hidden_state_swaps=0, replayed_games=0)

    def check(game, seat, step, events):
        obs = observe(game, seat, step)
        obs['view']['visible_events'] = deepcopy(events)
        p = Position.from_observation(obs)
        candidates, _ = menu_rl.menu(p, obs['action_templates'], 'combo')
        saved = deepcopy(candidates)
        old = critic_rl.actor_matrix(candidates)
        control = repair.actor_matrix(p, candidates)
        np.testing.assert_array_equal(control[:, :22], old)
        assert not control[:, 22].any()
        counts['unchanged_control_vectors'] += len(candidates)
        variants = {(m, c): repair.actor_matrix(p, candidates, monopoly=m, commitment=c)
                    for m in (False, True) for c in (False, True)}
        for x in variants.values():
            assert x.shape == (len(candidates), 23) and np.isfinite(x).all()
            # Same zero-weight action probabilities, including both repairs.
            np.testing.assert_array_equal(critic_rl.probabilities(x, np.zeros(len(x)), np.zeros(23)),
                                          critic_rl.probabilities(old, np.zeros(len(old)), np.zeros(22)))
        assert candidates == saved
        state = json.loads(game.native.state())
        for i, candidate in enumerate(candidates):
            moves = candidate['actions']
            if candidate['kind'] == 'MONOPOLY':
                native = from_state(state)
                apply(native, seat, moves[0])
                after_obs = observe(native, seat, step + 1)
                after_obs['view']['visible_events'] = events + [dict(step=step+1, player=seat, action=moves[0])]
                actual = Position.from_observation(after_obs)
                known = p.after(moves[0])
                np.testing.assert_array_equal(critic_rl.raw_features(actual.feature_values()),
                                              critic_rl.raw_features(known.feature_values()))
                counts['native_monopoly_effects'] += 1
            if len(moves) == 2 and moves[0].get('card') == 'YEAR_OF_PLENTY' and moves[-1]['type'] == 'end_turn':
                j = next(j for j, other in enumerate(candidates) if other['actions'] == moves[:1])
                np.testing.assert_array_equal(old[i], old[j])
                assert variants[False, True][i, -1] - variants[False, True][j, -1] == 1.
                counts['commitment_pairs'] += 1
        # Reverse only unavailable information. The policy's observable input,
        # and consequently every repaired vector, must remain identical.
        changed = deepcopy(state)
        changed['deck'].reverse()
        changed['rng']['words'].reverse()
        for other, player in enumerate(changed['players']):
            if other != seat:
                resources = player['resources']
                player['resources'] = resources[::-1] if isinstance(resources, list) else dict(zip(resources, reversed(list(resources.values()))))
                player['development'].reverse()
                player['new_development'].reverse()
        swapped = observe(from_state(changed), seat, step)
        swapped['view']['visible_events'] = deepcopy(events)
        assert swapped == obs
        q = Position.from_observation(swapped)
        alternatives, _ = menu_rl.menu(q, swapped['action_templates'], 'combo')
        for (m, c), expected in variants.items():
            np.testing.assert_array_equal(repair.actor_matrix(q, alternatives, monopoly=m, commitment=c), expected)
        counts['hidden_state_swaps'] += 1
        counts['menus'] += 1
        counts['candidates'] += len(candidates)

    def forbidden(*args, **kwargs):
        raise AssertionError('handcrafted value entered representation check')

    original = BuildPolicy.value
    BuildPolicy.value = forbidden
    try:
        rows = json.loads((root / 'smoke.json').read_text())
        for row in [r for r in rows if r['arm'] == 'combo-initial']:
            payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game = from_state(payload['initial_state'])
            events = []
            sampled = 0
            for step, (seat, action) in enumerate(payload['trace']):
                if seat == row['seat'] and game.phase == 'action' and sampled < 20:
                    check(game, seat, step, events)
                    sampled += 1
                apply(game, seat, action)
                if action['type'] == 'play_development':
                    events.append(dict(step=step+1, player=seat, action=action))
            counts['replayed_games'] += 1

        phi = PhiModel.load(root / 'source/src/catan_engine/phi_model.json')
        for card in ('MONOPOLY', 'YEAR_OF_PLENTY'):
            env, _ = setup(dict(board=61001, players=3, seat=-1, repeat=0, max_steps=5000), phi)
            g = env.game
            g.phase, g.current_player, g.acting_players = 'action', 0, [0]
            for player in g.players:
                for resource in Resource:
                    g.bank[resource] += player.resources[resource]
                    player.resources[resource] = 0
            holdings = [(0, 'GRAIN', 1), (1, 'ORE', 5), (2, 'ORE', 4), (1, 'BRICK', 2)] if card == 'MONOPOLY' else [(0, 'ORE', 3), (0, 'GRAIN', 1)]
            for seat, name, n in holdings:
                resource = Resource[name]
                g.players[seat].resources[resource] = n
                g.bank[resource] -= n
            g.development_deck.remove(card)
            g.players[0].development.append(card)
            native = RustGame(g)
            check(native, 0, 0, [])
            obs = observe(native, 0, 0)
            p = Position.from_observation(obs)
            candidates, _ = menu_rl.menu(p, obs['action_templates'], 'combo')
            if card == 'MONOPOLY':
                indices = [i for i, c in enumerate(candidates) if c['kind'] == card]
                old = repair.actor_matrix(p, candidates)
                new = repair.actor_matrix(p, candidates, monopoly=True)
                assert len({tuple(old[i]) for i in indices}) == 1
                assert len({tuple(new[i]) for i in indices}) == 3
        assert counts['commitment_pairs'] >= 15 and counts['native_monopoly_effects'] >= 5
    finally:
        BuildPolicy.value = original
    result = dict(scope='Feasibility only: same candidate menu, 23-feature control/repair matrices; no training or strength estimate.',
                  counts=counts, conclusion='Both established gaps can be made distinguishable without adding, removing, reordering or ranking actions. Zero-weight probabilities remain identical. Native own/public Monopoly effects and commitment distinctions checked. A matched training study remains necessary.')
    write(ROOT / 'work/action-feature-diagnosis-20261004/repair-audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
