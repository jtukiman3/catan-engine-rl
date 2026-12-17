#!/usr/bin/env python3
"""Supplemental cheap greedy controls, registered before viewing ablation wins."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
root=ROOT/'work/planning-prior-ablation-20261004'
sys.path.insert(0,str(root/'source/scripts'))
from planning_prior_ablation import game_job,verify,write


def main():
    import numpy as np
    p=verify(root)
    protocol=dict(registered_utc=datetime.now(timezone.utc).isoformat(),scope='Exploratory contextual comparison, added after ablation began but before its win outcomes were inspected; main four-way protocol remains unchanged.',purpose='Separate expected-card initializer improvement from benefit of evolution.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),arms=['greedy_prior0','greedy_prior1'])
    dest=root/'greedy-control-protocol.json'
    if not dest.exists():write(dest,protocol)
    tasks=[]
    for panel,spec in p['panels'].items():
        for b in range(spec['start'],spec['start']+spec['boards']):
            for seat in range(3):
                for prior in (False,True):
                    arm=f'greedy_prior{int(prior)}';cfg=dict(p['configs'][f'prior{int(prior)}-sequential0'],method='heuristic')
                    path=root/f'greedy_{panel}'/f'{b}-{seat}-{arm}.json.gz'
                    if not path.exists():tasks.append((str(root),f'greedy_{panel}',b,seat,arm,cfg,spec['opponent']))
    with ProcessPoolExecutor(max_workers=1) as pool:
        for row in pool.map(game_job,tasks):
            if row['outcome']!='completed':raise ValueError(row)
    print('72 greedy contextual control games completed.',flush=True)


if __name__=='__main__':main()
