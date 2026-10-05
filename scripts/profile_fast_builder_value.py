#!/usr/bin/env python3
"""Exact-search parity and interleaved timing of the unchanged Builder objective."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys
import time
from experiment_online_rl import configure,write,digest
import fast_builder_value as cached_features

ROOT=Path(__file__).resolve().parents[1]


def main():
    frozen=ROOT/'work/information-search-main-20261004/source'
    # Use the already frozen search engine/algorithm for both timing conditions.
    sys.path.insert(0,str(frozen/'scripts'));configure(frozen)
    import information_search as policy
    root=ROOT/'work/fast-builder-value-20261004';root.mkdir(exist_ok=True)
    cases=json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text())
    rows=[]
    for repeat in range(3):
        for i,case in enumerate(cases):
            outputs={}
            for active in ((False,True) if (repeat+i)%2==0 else (True,False)):
                context=cached_features.enabled() if active else nullcontext({})
                with context as stats:
                    started=time.perf_counter();cpu_start=time.process_time();plan,d=policy.search(case['observation'],111000000+i+repeat*1000,iterations=24)
                    elapsed=time.perf_counter()-started
                    rows.append(dict(case=i,repeat=repeat,cached=active,seconds=elapsed,cpu_seconds=time.process_time()-cpu_start,stats=dict(stats)))
                outputs[active]=(plan,{k:v for k,v in d.items() if k!='seconds'})
            assert outputs[False]==outputs[True]
            print('parity',repeat,i,flush=True)
    ratios=[];cpu_ratios=[]
    for repeat in range(3):
        for i in range(len(cases)):
            pair={r['cached']:r['seconds'] for r in rows if r['case']==i and r['repeat']==repeat};ratios.append(pair[False]/pair[True])
            cpu={r['cached']:r['cpu_seconds'] for r in rows if r['case']==i and r['repeat']==repeat};cpu_ratios.append(cpu[False]/cpu[True])
    result=dict(scope='27 paired fixed-iteration searches on nine development positions; alternating order under concurrent load. Exact plans and all non-timing tree statistics must match.',frozen_source=str(frozen),module_sha256=digest(Path(cached_features.__file__)),pairs=len(ratios),median_cpu_speedup=statistics.median(cpu_ratios),cpu_ratios=cpu_ratios,median_speedup=statistics.median(ratios),mean_speedup=statistics.mean(ratios),ratios=ratios,rows=rows)
    write(root/'summary.json',result);print('median wall/cpu speedup',result['median_speedup'],result['median_cpu_speedup'],flush=True)


if __name__=='__main__':main()
