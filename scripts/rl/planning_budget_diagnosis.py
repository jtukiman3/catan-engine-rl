#!/usr/bin/env python3
"""Fixed-simulation scaling and independent terminal-reference diagnosis."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(root):
    sys.path.insert(0, str(Path(root) / 'source/src'))
    sys.path.insert(0, str(Path(root) / 'source/scripts'))


def job(task):
    root, kind, index, observation, variant, count, replicate = task
    setup(root)
    import fast_builder_value
    with fast_builder_value.enabled():
        if kind == 'reference':
            from diagnose_planning import terminal_job
            # Separate world seeds from the earlier twelve-world diagnosis.
            result = terminal_job((root, index + 1000, observation, count))
            result['case'] = index
            return result
        import planning_lab as lab
        from experiment_planning_campaign import config
        method = variant.split('-')[0]
        cfg = config(method, seconds=None, tuned=variant.endswith('-tuned'))
        cfg['iterations'] = count
        plan, diagnostic = lab.search(observation, 421000000 + index*100000 + replicate*10000, cfg)
        choices = lab.menu(observation, 'small')
        selected = next(i for i, c in enumerate(choices) if c['actions'] == plan)
        return dict(case=index, variant=variant, iterations=count, replicate=replicate,
                    selected=selected, diagnostic=diagnostic)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT/'work/planning-campaign-20261004/source', root/'source',
                    ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('planning_budget_diagnosis.py', 'diagnose_planning.py'):
        shutil.copy2(ROOT/'scripts'/name, root/'source/scripts'/name)
    shutil.copy2(ROOT/'work/planning-campaign-20261004/cases.json', root/'cases.json')
    protocol = dict(purpose='Exploratory sample-efficiency diagnosis; cannot change locked arena selection.',
                    cases=9, variants=['flat', 'ismcts-original', 'ismcts-tuned', 'rhea-original', 'rhea-tuned'],
                    iterations=[8, 32, 128, 512], replicates=3, reference_worlds=128, workers=2,
                    deadline='2026-10-04T14:25:00+00:00',
                    order='Terminal reference first, then increasing budget with cases/variants/replicates interleaved.',
                    reference='All legal small-menu candidates followed by Builder until terminal, fresh common reconstructed worlds. This estimates conditional Builder continuation, not real replanning win rate.',
                    limitations='Nine archived development states are not independent games. Terminal reference is sampled and its best action has selection bias. Equal simulations are not equal time. No confirmatory significance claim.',
                    source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
                    cases_sha256=digest(root/'cases.json'))
    write(root/'protocol.json', protocol)
    print('Registered 540 fixed-budget searches and 128 fresh worlds per candidate.', flush=True)


def verify(root):
    p = json.loads((root/'protocol.json').read_text())
    for name, expected in p['source'].items():
        assert digest(root/name) == expected, name
    assert digest(root/'cases.json') == p['cases_sha256']
    return p


def run(root):
    p = verify(root)
    cases = json.loads((root/'cases.json').read_text())
    tasks = [(str(root), 'reference', i, c['observation'], None, p['reference_worlds'], None)
             for i, c in enumerate(cases)]
    tasks += [(str(root), 'search', i, c['observation'], v, n, r)
              for n in p['iterations'] for r in range(p['replicates'])
              for i, c in enumerate(cases) for v in p['variants']]
    deadline = datetime.fromisoformat(p['deadline']).timestamp()
    results = dict(reference=[], search=[])
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=p['workers']) as pool:
        pending = {}; it = iter(tasks); exhausted = False
        while pending or not exhausted:
            while len(pending) < p['workers'] and not exhausted:
                if time.time() >= deadline:
                    exhausted = True
                    break
                task = next(it, None)
                if task is None:
                    exhausted = True
                    break
                pending[pool.submit(job, task)] = task[1]
            if not pending:
                break
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                kind = pending.pop(future)
                results[kind].append(future.result())
                write(root/f'{kind}.json', results[kind])
                progress = dict(reference=len(results['reference']), search=len(results['search']),
                                expected_search=540, seconds=time.perf_counter()-started)
                write(root/'progress.json', progress)
                if kind == 'reference' or len(results['search']) % 15 == 0:
                    print(progress, flush=True)
    report(root)


def report(root):
    import numpy as np
    p = verify(root)
    reference = json.loads((root/'reference.json').read_text())
    searches = json.loads((root/'search.json').read_text()) if (root/'search.json').exists() else []
    assert len(reference) == p['cases'], 'incomplete terminal reference'
    values = {}; baselines = {}; cases = []
    for case in reference:
        assert all(r['terminal'] and r['cutoff'] is not None for r in case['rows']), 'capped reference'
        idx = case['case']; baselines[idx] = case['baseline']; values[idx] = []
        for ci in range(case['candidates']):
            rows = [r for r in case['rows'] if r['candidate'] == ci]
            values[idx].append(dict(win=float(np.mean([r['won'] for r in rows])),
                                    cutoff=float(np.mean([r['cutoff'] for r in rows]))))
        cases.append(dict(case=idx, baseline=case['baseline'], values=values[idx]))
    summary = dict(scope=p['reference'], cases=cases, terminal_continuations=sum(len(c['rows']) for c in reference),
                   searches=len(searches), methods={})
    for variant, count in itertools.product(p['variants'], p['iterations']):
        rows = [r for r in searches if r['variant'] == variant and r['iterations'] == count]
        if len(rows) != p['cases']*p['replicates']:
            continue
        stability = []; unanimous = 0
        for idx in values:
            selections = [r['selected'] for r in rows if r['case'] == idx]
            unanimous += len(set(selections)) == 1
            stability.extend(a == b for a, b in itertools.combinations(selections, 2))
        diffs = [values[r['case']][r['selected']]['win'] - values[r['case']][baselines[r['case']]]['win'] for r in rows]
        losses = [max(v['win'] for v in values[r['case']]) - values[r['case']][r['selected']]['win'] for r in rows]
        summary['methods'][f'{variant}-{count}'] = dict(searches=len(rows),
            unanimous_cases=unanimous, pairwise_seed_agreement=float(np.mean(stability)),
            conditional_win_difference_vs_greedy=float(np.mean(diffs)),
            gap_to_sampled_best=float(np.mean(losses)),
            mean_seconds=float(np.mean([r['diagnostic']['seconds'] for r in rows])),
            simulations=sum(r['diagnostic']['simulations'] for r in rows),
            caps=sum(r['diagnostic'].get('caps', 0) for r in rows))
    write(root/'summary.json', summary)
    print(json.dumps(summary['methods'], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'report'])
    parser.add_argument('--output', type=Path, default=ROOT/'work/planning-budget-diagnosis-20261004')
    args = parser.parse_args(); root = args.output.resolve()
    if args.command != 'prepare':
        frozen = root/'source/scripts/planning_budget_diagnosis.py'
        if Path(__file__).resolve() != frozen:
            os.execv(sys.executable, [sys.executable, str(frozen), args.command, '--output', str(root)])
    globals()[args.command](root)


if __name__ == '__main__':
    main()
