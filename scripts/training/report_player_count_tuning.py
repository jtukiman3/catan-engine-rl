"""Paired whole-board confidence intervals for the registered weight experiment."""
import json
from pathlib import Path
import numpy as np
from tune_player_count_builder import WORK, ROOT, provenance, write


def main():
    p=json.loads((WORK/'protocol.json').read_text())
    assert provenance()==p['sources']
    result=dict(protocol=p,counts={},games=0,replayed_actions=0)
    fingerprints={}
    for count in p['counts']:
        path=WORK/f'{count}p-evaluation.json'
        if not path.exists():
            continue
        rows=json.loads(path.read_text())
        cross_path=WORK/f'{count}p-cross.json'
        cross_rows=json.loads(cross_path.read_text()) if cross_path.exists() else []
        rows+=cross_rows
        model=json.loads((WORK/f'{count}p-model.json').read_text())
        history=json.loads((WORK/f'{count}p-training.json').read_text())
        training=[r for generation in history for r in generation['rows']+generation['confirmation']]
        train_seeds={r['seed'] for r in training}
        assert not train_seeds & {r['seed'] for r in rows}
        result['counts'][str(count)]=dict(weights=model['weights'],arms={})
        for rival in sorted({r['opponent'] for r in rows}):
            rs=[r for r in rows if r['opponent']==rival]
            seeds=sorted({r['seed'] for r in rs})
            draws=np.random.default_rng(472).integers(0,len(seeds),(10000,len(seeds)))
            arrays={}
            stats={}
            for policy in sorted({r['policy'] for r in rs}):
                selected=[r for r in rs if r['policy']==policy]
                assert len(selected)==len(seeds)*count
                assert {(r['seed'],r['seat']) for r in selected}=={(s,k) for s in seeds for k in range(count)}
                arrays[policy]=np.array([sum(r['won'] for r in selected if r['seed']==s)/count for s in seeds])
                stats[policy]=dict(games=len(selected),wins=sum(r['won'] for r in selected),
                    caps=sum(not r['complete'] for r in selected),win_rate=float(arrays[policy].mean()),
                    win_bounds=[sum(r['won'] for r in selected)/len(selected),sum(r['won'] or not r['complete'] for r in selected)/len(selected)],
                    ci95=np.quantile(arrays[policy][draws].mean(axis=1),[.025,.975]).tolist())
            delta=arrays['trained']-arrays['default']
            stats['trained_minus_default']=dict(mean=float(delta.mean()),
                ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
            for key in arrays:
                if key.startswith('from'):
                    delta=arrays['trained']-arrays[key]
                    stats[f'own_count_minus_{key}']=dict(mean=float(delta.mean()),
                        ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
            result['counts'][str(count)]['arms'][rival]=stats
        for row in rows+training:
            key=(count,row['seed'])
            if key in fingerprints:
                assert fingerprints[key]==row['layout_sha256']
            fingerprints[key]=row['layout_sha256']
            result['games']+=1
            result['replayed_actions']+=row['replayed']
    # Within each engine/board size, board identity must be disjoint between
    # train, evaluation and transfer, not merely have different seed numbers.
    for count in map(int,result['counts']):
        values=[v for (n,_),v in fingerprints.items() if n==count]
        assert len(values)==len(set(values))
    result['limitations']=['Marginal exploratory 95% bootstrap intervals; whole boards are sampling units.',
        'One optimization seed per count; not an estimate of training-run variability.',
        'No automatic promotion of trained weights to playable bots.',
        'Self-play-style opponents are frozen Builder; external transfer is ValueFunction only.',
        '5/6 board, host engine and paired-turn rules differ from the external 2/3/4 benchmark.']
    write(ROOT/'docs/benchmarks/player-count-tuning-2026-10-05.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='protocol'},indent=2))


if __name__=='__main__':
    main()
