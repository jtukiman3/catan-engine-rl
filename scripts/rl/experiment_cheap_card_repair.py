#!/usr/bin/env python3
"""Frozen, paired evaluation of cheap card valuation and candidate access repairs.

Run prepare, gate, run, report, replay in order. No training or online rollouts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/'work/cheap-card-repair-20261004'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(root):
    sys.path[:0] = [str(root/'source/scripts'), str(root/'source/src')]


@contextmanager
def repair(settings):
    import planning_lab as lab
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    old_menu, old_value = lab.menu, lab.candidate_value

    def menu(obs, mode):
        choices = deepcopy(old_menu(obs, mode))
        p = Position.from_observation(obs)
        if settings.get('known_cards'):
            # Enumerate legal deterministic resource-card outcomes. Monopoly's
            # total resource payoff follows from public bank and own holdings;
            # which opponent supplies it remains unknown.
            choices = [c for c in choices if c['kind'] not in ('MONOPOLY', 'YEAR_OF_PLENTY')]
            signatures = {json.dumps(c['actions'], sort_keys=True) for c in choices}
            for action in obs['action_templates']:
                if action.get('card') not in ('MONOPOLY', 'YEAR_OF_PLENTY'):
                    continue
                signature = json.dumps([action], sort_keys=True)
                if signature in signatures:
                    continue
                signatures.add(signature)
                after = p.after(action)
                choices.append(dict(actions=[deepcopy(action)], features=after.feature_values(),
                                    kind=action['card'], winning=after.scores()[p.seat] >= p.target))
        if settings.get('card_value'):
            builder = BuildPolicy(0)
            builder._remember(obs)
            for candidate in choices:
                if candidate['actions'][-1]['type'] == 'buy_development':
                    funded = p
                    for action in candidate['actions'][:-1]:
                        funded = funded.after(action)
                    candidate['expected_own'] = builder._purchase_value(funded)
        return choices

    def value(candidate, target, objective):
        v = old_value(candidate, target, objective)
        if 'expected_own' in candidate:
            v += candidate['expected_own'] - lab._BASE_VALUE(candidate, target)
        return v

    lab.menu, lab.candidate_value = menu, value
    try:
        yield
    finally:
        lab.menu, lab.candidate_value = old_menu, old_value


def job(task):
    root, panel, board, seat, arm, cfg, opponent = task
    root = Path(root)
    setup(root)
    import experiment_online_rl as engine
    import planning_lab as lab
    import fast_builder_value
    engine.make_policy = lab.make_policy
    with fast_builder_value.enabled(), repair(cfg):
        return engine.game_job((str(root/'source'), str(root/panel), board, seat,
                                arm, cfg, opponent, None, True))[0]


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT/'work/planning-campaign-20261004/source', root/'source',
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__, root/'source/scripts/experiment_cheap_card_repair.py')
    setup(root)
    from catan_engine.graph_experiment import initial
    base = dict(method='heuristic', menu='small', objective='own', horizon=2,
                card_value=False, known_cards=False)
    configs = dict(neutral=base, card_value=dict(base, card_value=True),
                   card_choices=dict(base, card_value=True, known_cards=True),
                   builder_candidate=dict(base, card_value=True, known_cards=True, menu='builder'),
                   builder=dict(base, method='builder'))
    panels = dict(primary=dict(start=551000000, boards=40, opponent='builder'),
                  transfer=dict(start=552000000, boards=20, opponent='search'))
    seen = set()
    for file in (ROOT/'work').glob('*/layouts.json'):
        for row in json.loads(file.read_text()):
            seen.add(row['fingerprint'])
    layouts = []
    for panel, spec in panels.items():
        for board in range(spec['start'], spec['start']+spec['boards']):
            _, fingerprint = initial(board, 3)
            assert fingerprint not in seen, 'Layout overlap'
            seen.add(fingerprint)
            layouts.append(dict(panel=panel, board=board, fingerprint=fingerprint))
    write(root/'layouts.json', layouts)
    write(root/'protocol.json', dict(registered_utc=datetime.now(timezone.utc).isoformat(),
        scope='Base3, 10VP, no domestic trades; frozen pip setup and Builder non-action handling; no training/search.',
        hypothesis='Fixing neutral development-purchase valuation improves cheap greedy play on fresh boards.',
        configs=configs, panels=panels, expected_games=900, workers=2,
        primary='card_value minus neutral against Builder, paired whole-board 10000-draw bootstrap 95% interval.',
        secondary='Known resource-card choices, Builder candidate access and all comparisons with actual Builder are exploratory; transfer is a generalization check.',
        stop='All 900 games, no outcome-based stopping or configuration selection; retain errors/caps explicitly.',
        limits='Expected card values reuse hand-written Builder utility and an exchangeability prior, not calibrated win probabilities. Known-card arm bundles exact effect scoring with access to all legal resource-card choices. Builder-candidate arm adds a heuristic proposal. No deployment promotion is automatic.',
        layout_sha256=digest(root/'layouts.json'),
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*'))
                if f.is_file() and '__pycache__' not in f.parts}))
    print('Registered 900 fresh paired games.', flush=True)


def verify(root):
    p = json.loads((root/'protocol.json').read_text())
    assert digest(root/'layouts.json') == p['layout_sha256']
    assert digest(Path(__file__)) == p['source']['source/scripts/experiment_cheap_card_repair.py']
    for name, expected in p['source'].items():
        assert digest(root/name) == expected, name
    return p


def gate(root):
    p = verify(root)
    setup(root)
    import planning_lab as lab
    import search_rollout
    from catan_engine.features import Position
    from catan_engine.graph_experiment import apply
    cases = json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text())
    count = 0
    for i, case in enumerate(cases):
        obs = case['observation']
        original = lab.menu(obs, 'small')
        for name, cfg in p['configs'].items():
            with repair(cfg):
                choices = lab.menu(obs, cfg['menu'])
                if name == 'neutral':
                    assert choices == original
                for candidate in choices:
                    game = search_rollout.world(obs, 553000000+i)
                    for action in candidate['actions']:
                        if game.winner is not None:
                            break
                        apply(game, obs['view']['you']['id'], action)
                    assert isinstance(lab.candidate_value(candidate, Position.from_observation(obs).target, 'own'), (float, int))
                    count += 1
    # Same interface gives no actual hidden state to the scorer. Native replay
    # below verifies every generated action; deterministic known-effect checks
    # are also performed on resource-card decisions encountered in the arena.
    write(root/'gate.json', dict(archived_states=len(cases), legal_candidates=count,
                                neutral_menu_parity=len(cases)))
    print('Gate passed:', count, 'candidate executions.', flush=True)


def run(root):
    p = verify(root)
    assert (root/'gate.json').exists()
    tasks = []
    for panel, spec in p['panels'].items():
        for board in range(spec['start'], spec['start']+spec['boards']):
            arms = list(p['configs'])
            random.Random(board).shuffle(arms)
            for seat in range(3):
                for arm in arms:
                    tasks.append((str(root), panel, board, seat, arm, p['configs'][arm], spec['opponent']))
    pending = [t for t in tasks if not (root/t[1]/f'{t[2]}-{t[3]}-{t[4]}.json.gz').exists()]
    completed = len(tasks)-len(pending)
    with ProcessPoolExecutor(max_workers=p['workers']) as pool:
        for row in pool.map(job, pending):
            completed += 1
            write(root/'progress.json', dict(completed=completed, expected=len(tasks)))
            if row['outcome'] == 'error':
                write(root/'error.json', row)
                raise RuntimeError(row)
            if completed % 30 == 0:
                print(f'{completed}/{len(tasks)} completed', flush=True)


def report(root):
    import numpy as np
    p = verify(root)
    result = {}
    for panel, spec in p['panels'].items():
        data = [json.loads(gzip.decompress(f.read_bytes())) for f in (root/panel).glob('*.gz')]
        table = {(v['summary']['board'], v['summary']['seat'], v['summary']['arm']):v for v in data}
        assert len(table) == len(data)
        boards = list(range(spec['start'], spec['start']+spec['boards']))
        assert len(data) == len(boards)*3*len(p['configs'])
        for board in boards:
            for seat in range(3):
                assert len({table[board, seat, a]['summary']['setup_hash'] for a in p['configs']}) == 1
        out = dict(games=len(data), boards=len(boards), errors=0, caps=0, rates={}, comparisons={})
        wins, caps = {}, {}
        for arm in p['configs']:
            values = [table[b, s, arm] for b in boards for s in range(3)]
            rows = [v['summary'] for v in values]
            wins[arm] = np.array([r['won'] for r in rows], float).reshape(-1, 3)
            caps[arm] = np.array([r['outcome'] != 'completed' for r in rows], float).reshape(-1, 3)
            out['errors'] += sum(r['outcome'] == 'error' for r in rows)
            out['caps'] += sum(r['outcome'] == 'truncated' for r in rows)
            buys = sum(actor == v['summary']['seat'] and a['type'] == 'buy_development'
                       for v in values for actor, a in v['trace'])
            out['rates'][arm] = dict(wins=int(wins[arm].sum()), games=len(rows),
                rate=float(wins[arm].mean()) if not caps[arm].any() else None,
                mean_seconds=float(np.mean([r['seconds'] for r in rows])), card_purchases=buys,
                cards_per_game=buys/len(rows))
        draws = np.random.default_rng(554000000).integers(0, len(boards), (10000, len(boards)))
        for a, b in [('card_value','neutral'), ('card_choices','card_value'),
                     ('builder_candidate','card_choices'), ('card_value','builder'),
                     ('card_choices','builder'), ('builder_candidate','builder')]:
            low = (wins[a]-wins[b]-caps[b]).mean(1)
            high = (wins[a]+caps[a]-wins[b]).mean(1)
            out['comparisons'][a+'_minus_'+b] = dict(
                difference=float(low.mean()) if not (caps[a].any() or caps[b].any()) else None,
                ci95=[float(np.quantile(low[draws].mean(1), .025)), float(np.quantile(high[draws].mean(1), .975))])
        result[panel] = out
    write(root/'summary.json', result)
    print(json.dumps(result, indent=2))


def replay(root):
    verify(root)
    setup(root)
    import search_rollout
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from catan_engine.features import Position
    from experiment_online_rl import state_hash
    count = actions = effects = 0
    for panel in ('primary', 'transfer'):
        for file in (root/panel).glob('*.gz'):
            v = json.loads(gzip.decompress(file.read_bytes()))
            game = from_state(v['initial_state'])
            for step, (seat, action) in enumerate(v['trace']):
                known = None
                if action.get('card') in ('MONOPOLY','YEAR_OF_PLENTY'):
                    known = Position.from_observation(search_rollout.observe(game, seat, step, [])).after(action).feature_values()
                apply(game, seat, action)
                if known is not None:
                    actual = Position.from_observation(search_rollout.observe(game, seat, step+1, [])).feature_values()
                    assert known == actual, (file, step, action)
                    effects += 1
                actions += 1
            assert state_hash(game) == v['summary']['final_hash']
            assert game.winner == v['summary']['winner']
            count += 1
    write(root/'replays.json', dict(exact_native_replays=count, actions=actions, exact_known_card_effects=effects))
    print(count, 'games replayed;', effects, 'known card effects matched.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','gate','run','report','replay'])
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    globals()[args.command](args.output.resolve())
