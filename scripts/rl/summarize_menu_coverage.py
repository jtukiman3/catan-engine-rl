#!/usr/bin/env python3
"""Descriptive action-space coverage of recorded training decisions."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from experiment_online_rl import write


def summarize(root):
    groups=defaultdict(lambda:dict(games=0,decisions=0,expanded_decisions=0,capped=0,funding_capped=0,added_chosen=0,added_available=0,triple_available=0,candidates=[],seconds=0.,wins=0))
    for update in sorted(root.glob('*/batch-*/update.json')):
        data=json.loads(update.read_text());method=update.parent.parent.name.rsplit('-',1)[0];out=groups[method]
        for row in data['games']:
            out['games']+=1;out['wins']+=row['won'];out['seconds']+=row['seconds']
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            for d in payload['decisions']:
                out['decisions']+=1;out['candidates'].append(len(d['old']))
                m=d.get('menu')
                if m:
                    out['expanded_decisions']+=1;out['capped']+=bool(m['capped']);out['funding_capped']+=bool(m['funding_capped'])
                    out['added_available']+=bool(m['added']);out['triple_available']+=m['max_purchases']>=3
                    out['added_chosen']+=d['action']>=m['candidates']-m['added']
    for out in groups.values():
        values=out.pop('candidates')
        out['candidate_count_quantiles']=dict(zip(['mean','median','p90','max'],map(float,[np.mean(values),np.median(values),np.quantile(values,.9),max(values)]))) if values else {}
        out['mean_game_seconds']=out['seconds']/out['games']
    result=dict(note='Descriptive training coverage only; learned choices exclude forced wins/singletons. Added means outside the original menu prefix. Caps flag any bounded search/retention incompleteness, not necessarily a missed good move. Source may be partially trained.',methods=dict(groups))
    write(root/'coverage.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
