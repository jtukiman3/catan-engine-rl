#!/usr/bin/env python3
"""Add exact known Builder-macro scoring; registered before inspecting arena wins."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import experiment_cheap_card_repair as base

ROOT = base.DEFAULT
ARM = 'known_builder_macro'
CFG = dict(method='heuristic', menu='builder', objective='own', horizon=2,
           card_value=True, known_cards=True)


@contextmanager
def exact_macro():
    import planning_lab as lab
    from catan_engine.features import Position
    original = lab.menu
    def menu(obs, mode):
        candidates = original(obs, mode)
        for c in candidates:
            if c['kind'] != 'builder':
                continue
            moves = c['actions']
            if not all(a['type'] in ('build_city','build_settlement','build_route','maritime_trade','end_turn')
                       or a.get('card') in ('MONOPOLY','YEAR_OF_PLENTY','KNIGHT') for a in moves):
                continue
            after = Position.from_observation(obs)
            for a in moves:
                if a['type'] != 'end_turn':
                    after = after.after(a)
            c['features'] = after.feature_values()
            c['winning'] = after.scores()[after.seat] >= after.target
        return candidates
    lab.menu = menu
    try:
        yield
    finally:
        lab.menu = original


def verify():
    p = base.verify(ROOT)
    extra = json.loads((ROOT/'macro-protocol.json').read_text())
    assert base.digest(Path(__file__)) == extra['runner_sha256']
    assert base.digest(ROOT/'protocol.json') == extra['parent_protocol_sha256']
    return p


def job(task):
    root, panel, board, seat, arm, cfg, opponent = task
    root = Path(root)
    base.setup(root)
    import experiment_online_rl as engine
    import planning_lab as lab
    import fast_builder_value
    engine.make_policy = lab.make_policy
    with fast_builder_value.enabled(), base.repair(cfg), exact_macro():
        return engine.game_job((str(root/'source'), str(root/panel), board, seat,
                                arm, cfg, opponent, None, True))[0]


def prepare():
    p = base.verify(ROOT)
    path = ROOT/'macro-protocol.json'
    assert not path.exists()
    base.write(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(),
        reason='Code/crafted-state diagnosis before inspecting arena outcomes: Builder card-plus-build proposals retain pre-action features in the legacy menu.',
        scope='One exploratory arm on all 60 parent boards/three seats (180 games); no change to frozen five-arm primary study.',
        config=CFG, arm=ARM, comparisons=['known_builder_macro minus builder_candidate', 'known_builder_macro minus builder'],
        uncertainty='10000 whole-board paired bootstrap draws, same primary and transfer panels.',
        stop='Complete 180 games; no outcome-based tuning.',
        parent_protocol_sha256=base.digest(ROOT/'protocol.json'), runner_sha256=base.digest(Path(__file__))))
    print('Registered 180 known-macro scoring games before outcome inspection.', flush=True)


def run():
    p = verify()
    tasks = []
    for panel, spec in p['panels'].items():
        for b in range(spec['start'], spec['start']+spec['boards']):
            for s in range(3):
                tasks.append((str(ROOT), 'macro_'+panel, b, s, ARM, CFG, spec['opponent']))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(job, tasks), 1):
            base.write(ROOT/'macro-progress.json', dict(completed=i, expected=180))
            assert row['outcome'] != 'error', row
    print('180 macro follow-up games completed.', flush=True)


def report():
    import numpy as np
    p = verify()
    result = {}
    for panel, spec in p['panels'].items():
        data = [json.loads(gzip.decompress(f.read_bytes())) for folder in (panel, 'macro_'+panel)
                for f in (ROOT/folder).glob('*.gz')]
        table = {(v['summary']['board'], v['summary']['seat'], v['summary']['arm']):v for v in data}
        boards = list(range(spec['start'], spec['start']+spec['boards']))
        arms = [ARM,'builder_candidate','builder']
        for b in boards:
            for s in range(3):
                assert len({table[b,s,a]['summary']['setup_hash'] for a in arms}) == 1
        wins, caps = {}, {}
        out = dict(rates={}, comparisons={})
        for a in arms:
            values = [table[b,s,a] for b in boards for s in range(3)]
            rows = [v['summary'] for v in values]
            wins[a] = np.array([r['won'] for r in rows], float).reshape(-1,3)
            caps[a] = np.array([r['outcome'] != 'completed' for r in rows], float).reshape(-1,3)
            out['rates'][a] = dict(wins=int(wins[a].sum()), games=len(rows),
                caps=int(caps[a].sum()), mean_seconds=float(np.mean([r['seconds'] for r in rows])))
        draws = np.random.default_rng(554000000).integers(0,len(boards),(10000,len(boards)))
        for b in arms[1:]:
            low = (wins[ARM]-wins[b]-caps[b]).mean(1)
            high = (wins[ARM]+caps[ARM]-wins[b]).mean(1)
            out['comparisons'][ARM+'_minus_'+b] = dict(difference=float(low.mean()) if not(caps[ARM].any() or caps[b].any()) else None,
                ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result[panel] = out
    base.write(ROOT/'macro-summary.json',result)
    print(json.dumps(result,indent=2))


def replay():
    verify()
    base.setup(ROOT)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    count = actions = 0
    hashes = {}
    for panel in ('macro_primary','macro_transfer'):
        for file in (ROOT/panel).glob('*.gz'):
            v = json.loads(gzip.decompress(file.read_bytes()))
            game = from_state(v['initial_state'])
            for seat, action in v['trace']:
                apply(game,seat,action)
                actions += 1
            assert state_hash(game) == v['summary']['final_hash']
            count += 1
            hashes[str(file.relative_to(ROOT))] = base.digest(file)
    assert count == 180
    base.write(ROOT/'macro-replays.json',dict(exact_native_replays=count,actions=actions,artifact_hashes=hashes))
    print(count,'macro games replayed.',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','report','replay'])
    args = p.parse_args()
    globals()[args.command]()
