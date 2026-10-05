#!/usr/bin/env python3
"""Prepare, train, evaluate and replay a bounded engine-interaction RL pilot."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from online_rl import FEATURES, checkpoint, load, make_policy, update

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO/'work/matched-plans-20261003/tree'
DEFAULT_OUTPUT = REPO/'work/online-rl-20261004'
REPLICATES = (17, 31, 53)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_hash(game):
    return hashlib.sha256(game.native.state().encode()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def configure(source):
    path = str(Path(source)/'src')
    if path not in sys.path:
        sys.path.insert(0, path)


def prepare(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    source = root/'source/src/catan_engine'
    source.mkdir(parents=True)
    originals = args.engine_source/'src/catan_engine'
    for pattern in ('*.py', '*.json', '_catan_native*.so'):
        for p in originals.glob(pattern):
            shutil.copy2(p, source/p.name)
    if not list(source.glob('_catan_native*.so')):
        raise ValueError('research source must contain a built native engine')
    for name in ('online_rl.py', 'experiment_online_rl.py'):
        target = root/'source/scripts'/name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(REPO/'scripts'/name, target)
    protocol = dict(version=1, date='2026-10-04',
        hypothesis='Online terminal-return updates improve a competent stochastic plan policy on fresh engine games, compared with its exact frozen initialization.',
        scope='Base Catan, 3 players, 10 VP, randomized layouts, no player trading; bank trades allowed. Frozen pip setup, card/robber/discard tactics and six-plan menu. Repeated gameplay plan decisions are learned.',
        data='Every update uses newly completed engine games played by the current focal policy. No fabricated position outcomes, approximate world model, fixed-continuation candidate labels or shaped rewards.',
        policy='Fixed hand-score logits / 2 plus a learned linear 15-feature residual; centered, fixed-scaled public afterstate features clipped to [-5,5]. Immediate winning plans forced; non-menu decisions frozen.',
        algorithm='Monte Carlo policy-only clipped PPO: +1 win / -1 loss, gamma=1, prior-batch mean-return baseline, clip=.2, four full-batch Adam steps at .03, norm clip=1, exact old-menu KL cap=.02 with step rejection. Adam moments restart per rollout batch. No value critic, entropy bonus or imitation loss.',
        training=dict(replicates=REPLICATES, batches=args.batches, batch_size=args.batch_size,
                      start=2100000+args.seed_offset, replicate_stride=10000,
                      opponents='Each batch: 50% Builder, 25% deterministic hand-menu, 25% uniformly chosen frozen initial/past batch checkpoint. Both rival seats use that kind. Pool changes only between batches.',
                      baseline='Per-replicate mean return from earlier batches; initial -1/3. A batch uses fixed focal weights and opponent pool.',
                      selection='Final scheduled batch only; no selection by test, training win rate or intermediate checkpoint.'),
        evaluation=dict(primary=dict(start=2200000+args.seed_offset, boards=args.primary_boards, opponent='builder'),
                        transfer=dict(start=2300000+args.seed_offset, boards=args.transfer_boards, opponent='search'),
                        arms=['initial', 'hand', *[f'final-{r}' for r in REPLICATES]],
                        rotations=3,
                        pairing='Identical starting board/deck, policy seeds and pip setup across arms. Engine owns RNG throughout; trajectories may consume chance differently. No counterfactual state resampling or dice injection.',
                        primary_estimand='Mean final-policy win rate over three fixed training replicates minus frozen stochastic initial policy, against Builder. 10,000 paired whole-board bootstrap draws, 95% interval. Seats and training replicates remain in their board cluster.',
                        secondary='Per-replicate differences, final versus deterministic hand, final VP, transfer to two-purchase-search opponents never present during training. No automatic promotion.',
                        limitations='Intervals capture board/chance variation conditional on three trained models; do not establish population-wide training stability or human strength.'),
        max_steps=5000,
        stop='Abort training on error/truncation; retain records. Evaluation caps have explicit worst/best win bounds. No reward/hyperparameter/feature revision after test results.',
        source={str(p.relative_to(root)): digest(p) for p in sorted((root/'source').rglob('*')) if p.is_file()},
        references=['https://arxiv.org/abs/1707.06347', 'https://arxiv.org/abs/1912.06680',
                    'https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/'])
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    layouts, seen = [], set()
    for path in args.exclude_layouts:
        seen.update(row['fingerprint'] for row in json.loads(path.read_text()))
    protocol['excluded_layouts'] = {str(path.resolve()): digest(path) for path in args.exclude_layouts}
    protocol['smoke_start'] = 2000000+args.seed_offset
    specs = [('smoke', protocol['smoke_start'], 6)]
    specs += [(f'train-{r}', protocol['training']['start']+i*10000, args.batches*args.batch_size) for i, r in enumerate(REPLICATES)]
    specs += [(k, v['start'], v['boards']) for k, v in protocol['evaluation'].items() if isinstance(v, dict)]
    for split, start, count in specs:
        for board in range(start, start+count):
            _, fingerprint = initial(board, 3)
            if fingerprint in seen:
                raise ValueError('duplicate layout across registered splits')
            seen.add(fingerprint)
            layouts.append(dict(split=split, board=board, fingerprint=fingerprint))
    write(root/'layouts.json', layouts)
    protocol['layout_sha256'] = digest(root/'layouts.json')
    write(root/'protocol.json', protocol)
    write(root/'initial.json', checkpoint([0.]*len(FEATURES)))
    print(f'Frozen protocol, source, initial policy and {len(layouts)} distinct layouts.', flush=True)


def verify(root):
    p = json.loads((root/'protocol.json').read_text())
    for name, sha in p['source'].items():
        if digest(root/name) != sha:
            raise ValueError(f'frozen source changed: {name}')
    for name in ('online_rl.py', 'experiment_online_rl.py'):
        if digest(Path(__file__).parent/name) != digest(root/'source/scripts'/name):
            raise ValueError('runner differs from frozen protocol source')
    if digest(root/'layouts.json') != p['layout_sha256']:
        raise ValueError('registered layouts changed')
    if load(root/'initial.json')['weights'] != [0.]*len(FEATURES):
        raise ValueError('initial policy changed')
    return p


def game_job(task):
    source, output, board, seat, arm, weights, opponent, rival_weights, collect = task
    configure(source)
    from catan_engine.graph_experiment import initial, observe, placement, apply
    from catan_engine.placement_experiment import seed
    from catan_engine.tactical import BuildPolicy
    from catan_engine.build_search import BuildSearchPolicy
    from catan_engine.matched_plans import MatchedPlanPolicy
    game, fingerprint = initial(board, 3)
    initial_state = json.loads(game.native.state())
    focal_seed = seed(board, seat, 'online-focal-v1')
    learner = MatchedPlanPolicy(focal_seed) if arm == 'hand' else make_policy(focal_seed, weights, collect=collect)
    agents = []
    for player in range(3):
        rival_seed = seed(board, player, 'online-rival-v1')
        rival = (BuildPolicy(rival_seed) if opponent == 'builder' else
                 BuildSearchPolicy(rival_seed) if opponent == 'search' else
                 MatchedPlanPolicy(rival_seed) if opponent == 'hand' else
                 make_policy(rival_seed, rival_weights))
        agents.append(learner if player == seat else rival)
    trace, events, setup_hash = [], [], None
    started, error = time.perf_counter(), None
    try:
        while game.winner is None and len(trace) < 5000:
            actor = game.acting_players[0]
            obs = observe(game, actor, len(trace))
            obs['view']['visible_events'] = list(events)
            action = placement(obs, board) if game.phase.startswith('setup_') else agents[actor].choose_action(obs)
            apply(game, actor, action)
            trace.append([actor, action])
            if action['type'] == 'play_development':
                events.append(dict(step=len(trace), player=actor, action=action))
            if setup_hash is None and not game.phase.startswith('setup_'):
                setup_hash = state_hash(game)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    outcome = 'error' if error else 'completed' if game.winner is not None else 'truncated'
    row = dict(board=board, seat=seat, arm=arm, opponent=opponent, fingerprint=fingerprint,
               outcome=outcome, winner=game.winner, won=game.winner == seat,
               reward=(1. if game.winner == seat else -1.) if outcome == 'completed' else None,
               steps=len(trace), turns=game.turn, final_vp=game.native.scores(True),
               setup_hash=setup_hash, final_hash=state_hash(game), seconds=time.perf_counter()-started,
               learned_choices=getattr(learner, 'choice_count', 0),
               hand_disagreements=getattr(learner, 'hand_disagreements', 0), error=error)
    decisions = getattr(learner, 'decisions', [])
    artifact = Path(output)/f'{board}-{seat}-{arm}.json.gz'
    artifact.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(summary=row, initial_state=initial_state, trace=trace, decisions=decisions)
    artifact.write_bytes(gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    row.update(artifact=str(artifact), artifact_sha256=digest(artifact))
    return row, decisions


def tasks_run(tasks, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(game_job, tasks, chunksize=1)


def smoke(args):
    p = verify(args.output)
    tasks = [(str(args.output/'source'), str(args.output/'smoke'), p['smoke_start']+i, i%3,
              'initial', [0.]*len(FEATURES), 'builder', None, True) for i in range(6)]
    rows = []
    for row, decisions in tasks_run(tasks, args.workers):
        rows.append(row)
        print(f"Smoke {row['board']}: {row['outcome']}, {row['learned_choices']} choices, {row['seconds']:.2f}s", flush=True)
        if row['outcome'] != 'completed':
            raise RuntimeError(row)
    write(args.output/'smoke.json', rows)


def train(args):
    root = args.output
    p = verify(root)
    settings = p['training']
    for index, replicate in enumerate(settings['replicates']):
        weights = load(root/'initial.json')['weights']
        opponents, returns, curve = [weights.copy()], [], []
        for batch in range(settings['batches']):
            destination = root/f'train-{replicate}'/f'batch-{batch}'
            completed = destination/'update.json'
            if completed.exists():
                result = json.loads(completed.read_text())
                if result['before'] != weights or result['protocol_sha256'] != digest(root/'protocol.json'):
                    raise ValueError('invalid resumed training batch')
                for row in result['games']:
                    if digest(row['artifact']) != row['artifact_sha256']:
                        raise ValueError('training trajectory changed')
                weights = result['after']
                returns.extend(row['reward'] for row in result['games'])
                opponents.append(weights.copy())
                curve.append(result['diagnostics'])
                continue
            baseline = float(np.mean(returns)) if returns else -1/3
            tasks = []
            rng = np.random.default_rng(replicate*1000+batch)
            for j in range(settings['batch_size']):
                i = batch*settings['batch_size']+j
                board = settings['start']+index*settings['replicate_stride']+i
                opponent = ('builder', 'builder', 'hand', 'past')[j%4]
                rival = opponents[int(rng.integers(len(opponents)))] if opponent == 'past' else None
                tasks.append((str(root/'source'), str(destination/'games'), board, i%3,
                              'learner', weights, opponent, rival, True))
            games, decisions = [], []
            for row, choices in tasks_run(tasks, args.workers):
                games.append(row)
                if row['outcome'] != 'completed':
                    write(destination/'failure.json', row)
                    raise RuntimeError('Training stopped: nonterminal/error game; artifact retained.')
                decisions.extend({**d, 'advantage': row['reward']-baseline} for d in choices)
            if not decisions:
                raise ValueError('batch contains no learnable decisions')
            before = weights.copy()
            weights, updates = update(weights, decisions)
            returns.extend(row['reward'] for row in games)
            opponents.append(weights.copy())
            diagnostics = dict(batch=batch, games=len(games), decisions=len(decisions),
                               win_rate=float(np.mean([r['won'] for r in games])), baseline=baseline,
                               weight_change=float(np.linalg.norm(np.asarray(weights)-before)), updates=updates)
            result = dict(protocol_sha256=digest(root/'protocol.json'), before=before, after=weights,
                          games=games, diagnostics=diagnostics)
            write(completed, result)
            curve.append(diagnostics)
            write(root/f'train-{replicate}/curve.json', curve)
            print(f"Replicate {replicate}, batch {batch+1}/{settings['batches']}: {len(decisions)} decisions, win {diagnostics['win_rate']:.3f}, weight change {diagnostics['weight_change']:.3f}", flush=True)
        write(root/f'final-{replicate}.json', checkpoint(weights, replicate=replicate,
              training_games=len(returns), protocol_sha256=digest(root/'protocol.json')))


def evaluate(args):
    root = args.output
    p = verify(root)
    weights = {a: load(root/f'{a}.json')['weights'] for a in p['evaluation']['arms'] if a != 'hand'}
    freeze = dict(protocol_sha256=digest(root/'protocol.json'),
                  checkpoints={a: digest(root/f'{a}.json') for a in weights})
    frozen_path = root/'evaluation-freeze.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != freeze:
        raise ValueError('evaluation models or protocol changed')
    write(frozen_path, freeze)
    for panel in ('primary', 'transfer'):
        spec = p['evaluation'][panel]
        tasks, rows = [], []
        for board in range(spec['start'], spec['start']+spec['boards']):
            for seat in range(3):
                for arm in p['evaluation']['arms']:
                    artifact = root/panel/f'{board}-{seat}-{arm}.json.gz'
                    if artifact.exists():
                        row = json.loads(gzip.decompress(artifact.read_bytes()))['summary']
                        if row['outcome'] == 'error':
                            raise RuntimeError(row)
                        row.update(artifact=str(artifact), artifact_sha256=digest(artifact))
                        rows.append(row)
                    else:
                        tasks.append((str(root/'source'), str(root/panel), board, seat, arm,
                                      weights.get(arm), spec['opponent'], None, False))
        for row, _ in tasks_run(tasks, args.workers):
            rows.append(row)
            if row['outcome'] == 'error':
                raise RuntimeError(row)
            if len(rows)%60 == 0:
                print(f"{panel}: {len(rows)}/{spec['boards']*3*len(p['evaluation']['arms'])} games", flush=True)
        write(root/f'{panel}.json', sorted(rows, key=lambda r: (r['board'], r['seat'], r['arm'])))
    report(root, p)


def report(root, p=None):
    p = verify(root) if p is None else p
    result = dict(protocol_sha256=digest(root/'protocol.json'), panels={})
    for panel in ('primary', 'transfer'):
        rows = json.loads((root/f'{panel}.json').read_text())
        spec, arms = p['evaluation'][panel], p['evaluation']['arms']
        boards = list(range(spec['start'], spec['start']+spec['boards']))
        table = {(r['board'], r['seat'], r['arm']): r for r in rows}
        expected = {(b,s,a) for b in boards for s in range(3) for a in arms}
        if set(table) != expected or len(table) != len(rows):
            raise ValueError('incomplete or duplicate evaluation panel')
        for b in boards:
            for s in range(3):
                if len({table[b,s,a]['setup_hash'] for a in arms}) != 1:
                    raise ValueError('unequal setup across arms')
        wins = {a: np.asarray([[table[b,s,a]['won'] for s in range(3)] for b in boards], float) for a in arms}
        caps = {a: np.asarray([[table[b,s,a]['outcome'] != 'completed' for s in range(3)] for b in boards], float) for a in arms}
        draws = np.random.default_rng(9417).integers(0, len(boards), (10000, len(boards)))
        final = [a for a in arms if a.startswith('final-')]
        wins['final_mean'] = np.mean([wins[a] for a in final], axis=0)
        caps['final_mean'] = np.mean([caps[a] for a in final], axis=0)
        comparisons = {}
        for a, b in [('final_mean','initial'), ('final_mean','hand'), ('initial','hand'), *[(a,'initial') for a in final]]:
            low = (wins[a]-wins[b]-caps[b]).mean(1)
            high = (wins[a]+caps[a]-wins[b]).mean(1)
            comparisons[f'{a}_minus_{b}'] = dict(
                difference=float(low.mean()) if not (caps[a].any() or caps[b].any()) else None,
                bounds=[float(low.mean()), float(high.mean())],
                ci95=[float(np.quantile(low[draws].mean(1), .025)), float(np.quantile(high[draws].mean(1), .975))])
        result['panels'][panel] = dict(games=len(rows), independent_boards=len(boards),
            errors=sum(r['outcome']=='error' for r in rows), caps=sum(r['outcome']=='truncated' for r in rows),
            arms={a: dict(wins=int(wins[a].sum()), games=wins[a].size,
                         win_rate=float(wins[a].mean()) if not caps[a].any() else None,
                         mean_final_vp=float(np.mean([table[b,s,a]['final_vp'][s] for b in boards for s in range(3)])) if not caps[a].any() else None,
                         learned_choices=sum(r['learned_choices'] for r in rows if r['arm']==a),
                         hand_disagreements=sum(r['hand_disagreements'] for r in rows if r['arm']==a)) for a in arms},
            comparisons=comparisons)
    result['training_games'] = sum(load(root/f'final-{r}.json')['metadata']['training_games'] for r in REPLICATES)
    write(root/'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


def replay(args):
    verify(args.output)
    configure(args.output/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checks = []
    for panel in ('smoke', 'primary', 'transfer'):
        records = json.loads((args.output/f'{panel}.json').read_text())
        selected = [records[0], records[len(records)//2], records[-1]]
        for row in selected:
            payload = json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game = from_state(payload['initial_state'])
            for actor, action in payload['trace']:
                apply(game, actor, action)
            if state_hash(game) != row['final_hash'] or game.winner != row['winner']:
                raise ValueError('replay differs')
            checks.append(dict(artifact=row['artifact'], final_hash=row['final_hash'], matched=True))
    write(args.output/'replay-checks.json', checks)
    print(f'{len(checks)} full-game replays matched exactly.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'smoke', 'train', 'evaluate', 'report', 'replay'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--engine-source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--primary-boards', type=int, default=80)
    parser.add_argument('--transfer-boards', type=int, default=40)
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--exclude-layouts', type=Path, action='append', default=[])
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.workers,args.batches,args.batch_size,args.primary_boards,args.transfer_boards) < 1:
        parser.error('counts must be positive')
    if args.batch_size%4 or args.batches*args.batch_size > 10000:
        parser.error('batch size must be divisible by four; at most 10,000 games per replicate')
    if max(args.primary_boards, args.transfer_boards) > 100000:
        parser.error('evaluation seed ranges must remain disjoint')
    if args.command == 'report':
        report(args.output)
    else:
        globals()[args.command](args)


if __name__ == '__main__':
    main()
