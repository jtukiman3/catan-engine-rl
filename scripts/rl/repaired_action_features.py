"""Feasibility-only representation repair over an unchanged A18 action menu.

No fitted policy or strength claim. Both switches are explicit so a later
factorial experiment can separate known-effect and commitment information.
The control uses the old 22 features plus a zero column.
"""
from copy import deepcopy

import numpy as np

import critic_rl

FEATURES = [*critic_rl.ACTOR_FEATURES, 'ends_turn']


def actor_matrix(position, candidates, *, monopoly=False, commitment=False):
    rows = deepcopy(candidates)
    if monopoly:
        for candidate in rows:
            actions = candidate['actions']
            if candidate['kind'] == 'MONOPOLY':
                if len(actions) != 1 or actions[0].get('card') != 'MONOPOLY':
                    raise ValueError('known-effect repair supports single Monopoly plays')
                # Only the actor consumes these features. Opponent-specific
                # post-Monopoly holdings remain unknown; do not use this as a
                # repaired critic state or a sampled complete world.
                candidate['features'] = position.after(actions[0]).feature_values()
    x = critic_rl.actor_matrix(rows)
    end = np.asarray([float(c['actions'][-1]['type'] == 'end_turn')
                      for c in rows]) if commitment else np.zeros(len(rows))
    if commitment:
        end -= end.mean()
    return np.column_stack([x, end])
