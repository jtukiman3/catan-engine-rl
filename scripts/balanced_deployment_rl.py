"""Sampled versus greedy deployment of frozen balanced self-play actors."""
import numpy as np
import balanced_menu_rl


def make_policy(seed, configuration, *, collect=False):
    if configuration['method'] != 'balanced_selfplay':
        raise ValueError('registered balanced-selfplay models only')
    mode = configuration['deployment']
    if mode not in ('sampled', 'greedy') or (mode == 'greedy' and collect):
        raise ValueError('invalid deployment mode or greedy training collection')
    agent = balanced_menu_rl.make_policy(seed, dict(balanced=True, weights=configuration['weights']), collect=collect)
    if mode == 'greedy':
        class MaximumProbability:
            def choice(self, count, *, p):
                # Includes the registered family-count base logits. This is
                # argmax of the fitted policy distribution, not weights alone.
                return int(np.argmax(p))
        agent.sampler = MaximumProbability()
    return agent
