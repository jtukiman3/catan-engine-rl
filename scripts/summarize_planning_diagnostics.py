#!/usr/bin/env python3
"""Summarize actual sample allocation and latency from recorded search decisions."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    panels = {}
    for panel in ('primary', 'transfer'):
        groups = defaultdict(list)
        for file in (args.root/panel).glob('*.gz'):
            payload = json.loads(gzip.decompress(file.read_bytes()))
            groups[payload['summary']['arm']].extend(payload['decisions'])
        results = {}
        for arm, decisions in sorted(groups.items()):
            searched = [d for d in decisions if d.get('simulations', 0)]
            if not searched:
                continue
            n = len(searched)
            simulations = sum(d['simulations'] for d in searched)
            result = dict(all_decisions=len(decisions), searched_decisions=n,
                          simulations=simulations,
                          mean_simulations=simulations/n,
                          simulation_quantiles=[float(x) for x in np.quantile([d['simulations'] for d in searched], [.1,.5,.9])],
                          decision_seconds_quantiles=[float(x) for x in np.quantile([d['seconds'] for d in searched], [.5,.95,.99])],
                          rollout_caps=sum(d.get('caps',0) for d in decisions),
                          no_completed_simulation_fallbacks=sum(d.get('completed')==0 for d in decisions),
                          terminal_fraction=sum(d.get('terminal',0) for d in searched)/simulations,
                          mean_candidates=float(np.mean([d['candidates'] for d in searched])))
            if 'visits' in searched[0]:
                deeper = sum(d.get('tree_decisions',0)-d['simulations'] for d in searched)
                revisits = sum(d.get('nonroot_revisits',0) for d in searched)
                result.update(mean_samples_per_candidate=float(np.mean([sum(d['visits'])/len(d['visits']) for d in searched])),
                              decisions_with_unvisited_root=sum(any(v==0 for v in d['visits']) for d in searched),
                              mean_visit_spread=float(np.mean([max(d['visits'])-min(d['visits']) for d in searched])),
                              deeper_tree_decisions=deeper, nonroot_revisits=revisits,
                              deeper_revisit_fraction=revisits/deeper if deeper else None)
            else:
                result.update(complete_comparisons_upper_bound_mean=float(np.mean([d['simulations']//4 for d in searched])),
                              accepted_challengers=sum(d.get('accepted',0) for d in searched),
                              mean_max_executed_genes=float(np.mean([d.get('max_tree_depth',0) for d in searched])))
            results[arm] = result
        panels[panel] = results
    output = args.root/'search-diagnostics.json'
    output.write_text(json.dumps(dict(quantiles=dict(simulations=[.1,.5,.9],decision_seconds=[.5,.95,.99]),panels=panels),indent=2,allow_nan=False)+'\n')
    print(output)


if __name__ == '__main__':
    main()
