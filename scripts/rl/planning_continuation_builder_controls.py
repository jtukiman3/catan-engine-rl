#!/usr/bin/env python3
"""Post-outcome exploratory Builder context for the registered continuation waves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
WAVES = ('planning-continuation-20261004', 'planning-continuation-repeat-20261004')


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(output):
    p = json.loads((output/'protocol.json').read_text())
    assert digest(Path(__file__)) == p['runner_sha256']
    for name, expected in p['parent_protocols'].items():
        root = ROOT/'work'/name
        assert digest(root/'protocol.json') == expected
        parent = json.loads((root/'protocol.json').read_text())
        for filename, checksum in parent['source'].items():
            assert digest(root/filename) == checksum, filename
    return p


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    p = dict(registered_utc=datetime.now(timezone.utc).isoformat(),
        scope='Exploratory controls registered AFTER inspecting first continuation-wave outcomes and BEFORE these Builder controls ran. No new planner or change to registered root/full contrasts.',
        purpose='Compare the root-focused RHEA lead with unchanged Builder on the same boards; do not compare win rates across different board sets.',
        arms=['builder_context'], workers=2, expected_games=180,
        panels='All boards and all seats from both frozen continuation waves, preserving each original opponent.',
        uncertainty='10000 paired whole-board bootstrap draws on complete clusters. All five planner-versus-Builder contrasts are exploratory.',
        runner_sha256=digest(Path(__file__)),
        parent_protocols={name:digest(ROOT/'work'/name/'protocol.json') for name in WAVES})
    write(output/'protocol.json',p)
    shutil.copy2(__file__,output/'runner.py')
    print('Registered 180 exploratory same-board Builder control games.',flush=True)


def job(task):
    root = Path(task[0])
    sys.path[:0] = [str(root/'source/scripts'),str(root/'source/src')]
    from experiment_planning_campaign import game_job
    return game_job(task)


def run(output):
    verify(output)
    tasks = []
    for name in WAVES:
        root = ROOT/'work'/name; parent = json.loads((root/'protocol.json').read_text())
        cfg = dict(method='builder',menu='small',objective='own',horizon=2,seconds=.5)
        for panel, spec in parent['panels'].items():
            for board in range(spec['start'],spec['start']+spec['boards']):
                for seat in range(3):
                    tasks.append((str(root),f'builder_{panel}',board,seat,'builder_context',cfg,spec['opponent']))
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(job,tasks):
            rows.append(row)
            write(output/'progress.json',dict(completed=len(rows),expected=len(tasks)))
            assert row['outcome']!='error',row
    write(output/'rows.json',rows)
    replay(output)


def replay(output):
    verify(output)
    root = ROOT/'work'/WAVES[0]
    sys.path[:0] = [str(root/'source/scripts'),str(root/'source/src')]
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    count = 0
    for name in WAVES:
        for panel in ('primary','transfer'):
            for file in (ROOT/'work'/name/f'builder_{panel}').glob('*.gz'):
                payload=json.loads(gzip.decompress(file.read_bytes()));game=from_state(payload['initial_state'])
                for seat,action in payload['trace']:
                    apply(game,seat,action)
                assert state_hash(game)==payload['summary']['final_hash'] and game.winner==payload['summary']['winner']
                count+=1
    write(output/'replays.json',dict(exact_native_replays=count))
    print(count,'Builder controls replayed exactly.',flush=True)


def report(output):
    import numpy as np
    p = verify(output); result = dict(scope=p['scope'],panels={})
    for panel in ('primary','transfer'):
        payloads = []; expected = []; configs = None
        for name in WAVES:
            root=ROOT/'work'/name;parent=json.loads((root/'protocol.json').read_text())
            configs=parent['configs'];spec=parent['panels'][panel]
            expected.extend(range(spec['start'],spec['start']+spec['boards']))
            for directory in (panel,f'builder_{panel}'):
                payloads.extend(json.loads(gzip.decompress(f.read_bytes())) for f in (root/directory).glob('*.gz'))
        arms=[*configs,'builder_context'];rows=[v['summary'] for v in payloads]
        table={(r['board'],r['seat'],r['arm']):r for r in rows}
        assert len(table)==len(rows)
        boards=[b for b in expected if all((b,s,a) in table for s in range(3) for a in arms)]
        out=dict(games=len(rows),complete_boards=len(boards),expected_boards=len(expected),
                 errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),rates={},comparisons={})
        if boards:
            for b in boards:
                for s in range(3):
                    assert len({table[b,s,a]['setup_hash'] for a in arms})==1
            wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in arms}
            caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in arms}
            draws=np.random.default_rng(451000000).integers(0,len(boards),(10000,len(boards)))
            for a in arms:
                times=[table[b,s,a]['seconds'] for b in boards for s in range(3)]
                out['rates'][a]=dict(wins=int(wins[a].sum()),games=len(boards)*3,
                    rate=float(wins[a].mean()) if not caps[a].any() else None,mean_game_seconds=float(np.mean(times)))
            for a in configs:
                b='builder_context';low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
                out['comparisons'][f'{a}_minus_builder']=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,
                    ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result['panels'][panel]=out
    write(output/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run','replay','report'])
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-continuation-builder-controls-20261004')
    args=parser.parse_args();globals()[args.command](args.output.resolve())
