#!/usr/bin/env python3
"""Isolate searching future own moves versus a fixed Builder continuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(root):
    sys.path.insert(0, str(Path(root)/'source/src'))
    sys.path.insert(0, str(Path(root)/'source/scripts'))


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT/'work/planning-campaign-20261004/source', root/'source',
                    ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('experiment_planning_continuation.py', 'planning_continuation_tree.py'):
        shutil.copy2(ROOT/'scripts'/name, root/'source/scripts'/name)
    shutil.copy2(ROOT/'work/planning-campaign-20261004/cases.json', root/'cases.json')
    setup(root)
    from experiment_planning_campaign import config
    from catan_engine.graph_experiment import initial
    configs = {'flat':dict(config('flat'), root_only=False)}
    for method in ('ismcts', 'rhea'):
        for root_only in (False, True):
            configs[f'{method}-{ "root" if root_only else "full"}'] = dict(config(method), root_only=root_only)
    protocol = dict(scope='Exploratory mechanistic continuation ablation; cannot change main selection.',
        hypothesis='Under a tiny budget, unlearned future own choices can be worse than fixed Builder continuation.',
        configs=configs, panels=dict(primary=dict(start=431000000, boards=20, opponent='builder'),
                                    transfer=dict(start=432000000, boards=10, opponent='search')),
        budget='All arms .5 soft seconds, original small menu, own cutoff, two-cycle horizon. Original UCT exploration and original RHEA mutation. Root-only MCTS disables deeper tree decisions; root-only RHEA has one gene. All later choices use Builder.',
        contrasts=['ismcts-root minus ismcts-full', 'rhea-root minus rhea-full'],
        uncertainty='10000 paired whole-board bootstrap draws. Complete boards only; retain missing games, caps and errors. Exploratory, no multiple-comparison significance claims.',
        scheduling='Queued until main campaign native replay finishes, at most two workers, dispatch stops 14:40 UTC. Finish in-flight games. Interleave primary and transfer full boards.',
        deadline='2026-10-04T14:40:00+00:00',
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*'))
                if f.is_file() and '__pycache__' not in f.parts},
        cases_sha256=digest(root/'cases.json'))
    seen = set()
    for file in (ROOT/'work').glob('*/layouts.json'):
        seen.update(r['fingerprint'] for r in json.loads(file.read_text()))
    layouts = []
    for panel, spec in protocol['panels'].items():
        for board in range(spec['start'], spec['start']+spec['boards']):
            _, fp = initial(board, 3)
            assert fp not in seen, 'overlapping layout'
            seen.add(fp); layouts.append(dict(panel=panel, board=board, fingerprint=fp))
    write(root/'layouts.json', layouts)
    protocol['layouts_sha256'] = digest(root/'layouts.json')
    write(root/'protocol.json', protocol)
    print('Registered 450 continuation-ablation games, five arms, fresh layouts.', flush=True)


def verify(root):
    p = json.loads((root/'protocol.json').read_text())
    for name, expected in p['source'].items():
        assert digest(root/name) == expected, name
    for name in ('cases', 'layouts'):
        assert digest(root/f'{name}.json') == p[f'{name}_sha256']
    return p


def gate(root):
    verify(root); setup(root)
    import planning_continuation_tree as tree
    import planning_lab_tree as original
    import planning_lab_rhea as evolution
    cases = json.loads((root/'cases.json').read_text()); checks = []
    for i, case in enumerate(cases):
        obs = case['observation']; seed = 433000000+i
        a, d = original.search(obs, seed, iterations=16)
        b, e = tree.search(obs, seed, iterations=16)
        assert a == b and {k:v for k,v in d.items() if k!='seconds'} == {k:v for k,v in e.items() if k!='seconds'}
        _, t = tree.search(obs, seed, iterations=16, root_only=True)
        _, r = evolution.search(obs, seed, iterations=16, length=1)
        assert t['max_tree_depth'] == r['max_tree_depth'] == 1
        assert t['nonroot_revisits'] == 0
        assert t['caps'] == r['caps'] == 0
        checks.append(dict(case=i, original_parity=True, root_only_depth=1))
    write(root/'gate.json', dict(checks=checks))
    print('Nine original-parity and root-only-depth checks passed.', flush=True)


def game_job(task):
    root = Path(task[0]); setup(root)
    import planning_lab as lab
    import planning_continuation_tree as tree
    import experiment_online_rl as engine
    import fast_builder_value
    cfg = task[5]; base_tree = lab.tree.search; base_rhea = lab.evolution.search
    def tree_search(obs, seed, **kwargs):
        saved = tree.candidates, tree.utility, tree._candidate_value
        tree.candidates, tree.utility, tree._candidate_value = lab.tree.candidates, lab.tree.utility, lab.tree._candidate_value
        try:
            return tree.search(obs, seed, root_only=cfg['root_only'], **kwargs)
        finally:
            tree.candidates, tree.utility, tree._candidate_value = saved
    def rhea_search(obs, seed, **kwargs):
        if cfg['root_only']:
            kwargs['length'] = 1
        return base_rhea(obs, seed, **kwargs)
    lab.tree.search = tree_search; lab.evolution.search = rhea_search
    engine.make_policy = lab.make_policy
    try:
        with fast_builder_value.enabled():
            return engine.game_job((str(root/'source'), str(root/task[1]), *task[2:], None, True))[0]
    finally:
        lab.tree.search = base_tree; lab.evolution.search = base_rhea


def run(root):
    p = verify(root)
    assert (root/'gate.json').exists(), 'gate required'
    tasks = []
    for i in range(max(s['boards'] for s in p['panels'].values())):
        for panel, spec in p['panels'].items():
            if i >= spec['boards']:
                continue
            board = spec['start']+i; arms = list(p['configs']); random.Random(board).shuffle(arms)
            for seat in range(3):
                tasks.extend((str(root), panel, board, seat, a, p['configs'][a], spec['opponent']) for a in arms)
    deadline = datetime.fromisoformat(p['deadline']).timestamp()
    rows = []; todo = []
    for task in tasks:
        file = root/task[1]/f'{task[2]}-{task[3]}-{task[4]}.json.gz'
        if file.exists():
            rows.append(json.loads(gzip.decompress(file.read_bytes()))['summary'])
        else:
            todo.append(task)
    with ProcessPoolExecutor(max_workers=2) as pool:
        running = {}; it = iter(todo); exhausted = False
        while running or not exhausted:
            while len(running) < 2 and not exhausted:
                if time.time() >= deadline:
                    exhausted = True; break
                task = next(it, None)
                if task is None:
                    exhausted = True; break
                running[pool.submit(game_job, task)] = task
            if not running:
                break
            done, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                running.pop(future); row = future.result(); rows.append(row)
                write(root/'progress.json', dict(completed=len(rows), expected=len(tasks)))
                assert row['outcome'] != 'error', row
                if len(rows)%15 == 0:
                    print(f'{len(rows)}/{len(tasks)} games completed', flush=True)
    report(root)


def report(root):
    import numpy as np
    p = verify(root); result = {}
    for panel, spec in p['panels'].items():
        payloads = [json.loads(gzip.decompress(f.read_bytes())) for f in (root/panel).glob('*.gz')]
        rows = [v['summary'] for v in payloads]; table = {(r['board'],r['seat'],r['arm']):r for r in rows}
        boards = [b for b in range(spec['start'],spec['start']+spec['boards']) if all((b,s,a) in table for s in range(3) for a in p['configs'])]
        out = dict(games=len(rows), expected_games=spec['boards']*3*len(p['configs']), complete_boards=len(boards),
                   errors=sum(r['outcome']=='error' for r in rows), caps=sum(r['outcome']=='truncated' for r in rows), rates={}, comparisons={})
        if boards:
            for b in boards:
                for s in range(3):
                    assert len({table[b,s,a]['setup_hash'] for a in p['configs']}) == 1
            wins = {a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in p['configs']}
            caps = {a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in p['configs']}
            draws = np.random.default_rng(434000000).integers(0,len(boards),(10000,len(boards)))
            for a in wins:
                decisions = [d for v in payloads if v['summary']['arm']==a for d in v['decisions'] if d.get('simulations',0)]
                out['rates'][a] = dict(wins=int(wins[a].sum()), games=len(boards)*3,
                    rate=float(wins[a].mean()) if not caps[a].any() else None,
                    mean_simulations=float(np.mean([d['simulations'] for d in decisions])),
                    mean_decision_seconds=float(np.mean([d['seconds'] for d in decisions])),
                    rollout_caps=sum(d.get('caps',0) for d in decisions))
            for method in ('ismcts','rhea'):
                a,b = f'{method}-root',f'{method}-full'
                low = (wins[a]-wins[b]-caps[b]).mean(1); high = (wins[a]+caps[a]-wins[b]).mean(1)
                out['comparisons'][f'{a}_minus_{b}'] = dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,
                    ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result[panel] = out
    write(root/'summary.json', result)
    print(json.dumps(result,indent=2),flush=True)


def replay(root):
    verify(root); setup(root)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    count = 0
    for panel in ('primary','transfer'):
        for file in (root/panel).glob('*.gz'):
            payload = json.loads(gzip.decompress(file.read_bytes())); game = from_state(payload['initial_state'])
            for seat, action in payload['trace']:
                apply(game,seat,action)
            assert state_hash(game)==payload['summary']['final_hash'] and game.winner==payload['summary']['winner']
            count += 1
    write(root/'replays.json',dict(exact_native_replays=count)); print(count,'replays matched',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','gate','run','report','replay'])
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-continuation-20261004')
    args = parser.parse_args(); root = args.output.resolve()
    if args.command!='prepare':
        frozen=root/'source/scripts/experiment_planning_continuation.py'
        if Path(__file__).resolve()!=frozen:
            os.execv(sys.executable,[sys.executable,str(frozen),args.command,'--output',str(root)])
    globals()[args.command](root)


if __name__=='__main__':
    main()
