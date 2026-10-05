#!/usr/bin/env python3
"""Pool the two pre-outcome registered continuation waves by complete boards."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('docs/benchmarks/planning-continuation-pooled-2026-10-04.json'))
    args = parser.parse_args()
    protocols = [json.loads((r/'protocol.json').read_text()) for r in args.roots]
    configs = protocols[0]['configs']
    assert all(p['configs']==configs for p in protocols)
    output = dict(scope='Two fresh-board waves registered before any continuation-arena outcomes; exploratory paired board-cluster comparison.',
                  protocols={str(r):hashlib.sha256((r/'protocol.json').read_bytes()).hexdigest() for r in args.roots},panels={})
    for panel in ('primary','transfer'):
        payloads = []; expected_boards = []
        for root, protocol in zip(args.roots, protocols):
            spec = protocol['panels'][panel]
            expected_boards.extend(range(spec['start'],spec['start']+spec['boards']))
            payloads.extend(json.loads(gzip.decompress(f.read_bytes())) for f in (root/panel).glob('*.gz'))
        assert len(set(expected_boards))==len(expected_boards)
        rows = [p['summary'] for p in payloads]
        table = {(r['board'],r['seat'],r['arm']):r for r in rows}
        assert len(table)==len(rows)
        boards = [b for b in expected_boards if all((b,s,a) in table for s in range(3) for a in configs)]
        result = dict(games=len(rows), expected_games=len(expected_boards)*3*len(configs),
                      complete_boards=len(boards), expected_boards=len(expected_boards),
                      errors=sum(r['outcome']=='error' for r in rows), caps=sum(r['outcome']=='truncated' for r in rows),
                      rates={}, comparisons={})
        if boards:
            for b in boards:
                for s in range(3):
                    assert len({table[b,s,a]['setup_hash'] for a in configs})==1
            wins = {a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in configs}
            caps = {a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in configs}
            draws = np.random.default_rng(444000000).integers(0,len(boards),(10000,len(boards)))
            for a in configs:
                games = [p for p in payloads if p['summary']['arm']==a and p['summary']['board'] in boards]
                decisions = [d for p in games for d in p['decisions'] if d.get('simulations',0)]
                result['rates'][a] = dict(wins=int(wins[a].sum()),games=len(boards)*3,
                    rate=float(wins[a].mean()) if not caps[a].any() else None,
                    mean_game_seconds=float(np.mean([g['summary']['seconds'] for g in games])),
                    mean_simulations=float(np.mean([d['simulations'] for d in decisions])),
                    mean_decision_seconds=float(np.mean([d['seconds'] for d in decisions])),
                    rollout_caps=sum(d.get('caps',0) for d in decisions))
            for method in ('ismcts','rhea'):
                a,b = f'{method}-root',f'{method}-full'
                low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
                result['comparisons'][f'{a}_minus_{b}']=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,
                    ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        output['panels'][panel]=result
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps(output['panels'],indent=2))


if __name__=='__main__':
    main()
