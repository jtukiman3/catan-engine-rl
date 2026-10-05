"""Opt-in online policy-gradient pilot on the frozen research engine.

The policy learns preferences between existing public plan candidates. Actual
engine games supply all returns; no counterfactual rollout labels are fitted.
NumPy is required only by this research module, not the playable game.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FEATURES = ['vp', 'income_total', 'income_variety', 'expansion_quality',
            'route_capped', 'knights_capped', 'development_cards', 'hand_size',
            'discard_risk', 'city_wait', 'settlement_wait', 'expansion_sites',
            'expansion_now', 'expansion_best_pips', 'route_length']
SCALE = np.array([2, 1, 3, 20, 2, 2, 2, 5, 5, 10, 10, 10, 5, 12, 5], float)
TEMPERATURE = 2.0


def design(candidates):
    rows = []
    for c in candidates:
        f = c['features']
        rows.append([f['vp'], f['income_total'], f['income_variety'], f['expansion_quality'],
                     min(f['route_length'], 4), min(f['knights'], 3), f['development_cards'],
                     f['hand_size'], f['discard_risk'], f['afford_city'] * (1-f['dead_city']),
                     f['afford_settlement'] * (1-f['dead_settlement']),
                     f['expansion_sites'], f['expansion_now'], f['expansion_best_pips'], f['route_length']])
    x = np.asarray(rows, float)
    x = np.clip((x-x.mean(0))/SCALE, -5, 5)
    base = np.asarray([c['hand_score'] for c in candidates], float)/TEMPERATURE
    return x, base-base.max()


def probabilities(x, base, weights):
    logits = np.asarray(base) + np.asarray(x) @ np.asarray(weights)
    if not np.isfinite(logits).all():
        raise ValueError('nonfinite policy logits')
    exp = np.exp(logits-logits.max())
    return exp/exp.sum()


def surrogate(weights, decisions, *, clip=.2):
    """Clipped Monte Carlo PPO objective and analytic gradient; no critic.

    Each advantage is terminal return minus an earlier-batch baseline. Each
    decision is one selected multi-action plan, never its forced sub-actions.
    The old distribution stays fixed through all updates to a collected batch.
    """
    gradient = np.zeros_like(weights, dtype=float)
    objective = kl = clipped = 0.
    for d in decisions:
        x, base, old = np.asarray(d['x']), np.asarray(d['base']), np.asarray(d['old'])
        action, advantage = d['action'], d['advantage']
        p = probabilities(x, base, weights)
        ratio = p[action]/old[action]
        objective += min(ratio*advantage, np.clip(ratio, 1-clip, 1+clip)*advantage)
        active = (advantage >= 0 and ratio <= 1+clip) or (advantage < 0 and ratio >= 1-clip)
        if active:
            gradient += advantage*ratio*(x[action]-p@x)
        clipped += not active
        positive = old > 0
        kl += float(np.sum(old[positive]*(np.log(old[positive])-np.log(np.maximum(p[positive], 1e-300)))))
    n = max(1, len(decisions))
    return objective/n, gradient/n, kl/n, clipped/n


def update(weights, decisions, *, epochs=4, learning_rate=.03, max_kl=.02):
    """Four full-batch Adam ascent steps, rejecting steps beyond exact menu KL."""
    w = np.array(weights, float).copy()
    m, v, history = np.zeros_like(w), np.zeros_like(w), []
    for epoch in range(1, epochs+1):
        objective, g, kl, clipped = surrogate(w, decisions)
        norm = np.linalg.norm(g)
        if norm > 1:
            g /= norm
        m, v = .9*m+.1*g, .999*v+.001*g*g
        proposal = w + learning_rate*(m/(1-.9**epoch))/(np.sqrt(v/(1-.999**epoch))+1e-8)
        after, _, next_kl, _ = surrogate(proposal, decisions)
        accepted = next_kl <= max_kl
        history.append(dict(epoch=epoch, objective=objective, proposal_objective=after,
                            gradient_norm=float(norm), kl=kl, proposal_kl=next_kl,
                            clipped=clipped, accepted=accepted))
        if not accepted:
            break
        w = proposal
    return w.tolist(), history


def checkpoint(weights, **metadata):
    return dict(version=1, features=FEATURES, scale=SCALE.tolist(), temperature=TEMPERATURE,
                weights=list(weights), scope='base_3p_repeated_two_purchase_menu',
                objective='terminal_win_loss', metadata=metadata)


def load(path):
    data = json.loads(Path(path).read_text())
    if (data.get('version') != 1 or data.get('features') != FEATURES
            or data.get('scale') != SCALE.tolist() or data.get('temperature') != TEMPERATURE
            or data.get('scope') != 'base_3p_repeated_two_purchase_menu'
            or data.get('objective') != 'terminal_win_loss'):
        raise ValueError('unsupported online policy checkpoint')
    w = np.asarray(data['weights'], float)
    if w.shape != (len(FEATURES),) or not np.isfinite(w).all():
        raise ValueError('invalid online policy weights')
    return data


def make_policy(rng_seed, weights, *, collect=False):
    # Delayed imports let math tests run without a research-engine checkout.
    from catan_engine.build_search import BuildSearchPolicy
    from catan_engine.matched_plans import MatchedPlanPolicy, menu

    class OnlinePlanPolicy(MatchedPlanPolicy):
        def __init__(self):
            super().__init__(rng_seed)
            self.weights = np.asarray(weights, float)
            if self.weights.shape != (len(FEATURES),) or not np.isfinite(self.weights).all():
                raise ValueError('invalid policy weights')
            self.sampler = np.random.default_rng(rng_seed)
            self.decisions = []
            self.choice_count = self.hand_disagreements = 0

        def _extra_plan(self, position):
            baseline = BuildSearchPolicy._extra_plan(self, position)
            if self.preserve_cards or any(a['type'] == 'buy_development' for a in baseline or []):
                return baseline
            candidates = menu(position)
            winning = [i for i, c in enumerate(candidates) if c['winning']]
            if winning:
                return candidates[winning[0]]['actions']
            if len(candidates) == 1:
                return candidates[0]['actions']
            x, base = design(candidates)
            p = probabilities(x, base, self.weights)
            chosen = int(self.sampler.choice(len(p), p=p))
            self.choice_count += 1
            self.hand_disagreements += int(chosen != int(np.argmax(base)))
            if collect:
                self.decisions.append(dict(x=x.tolist(), base=base.tolist(), old=p.tolist(),
                                           action=chosen, turn=position.turn))
            return candidates[chosen]['actions']

    return OnlinePlanPolicy()


def factory(rng_seed):
    """Headless plugin: PYTHONPATH=scripts:<frozen-source>/src, online_rl:factory."""
    return make_policy(rng_seed, load(os.environ['CATAN_ONLINE_MODEL'])['weights'])
