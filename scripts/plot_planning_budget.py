#!/usr/bin/env python3
"""Plot diagnostic scaling without presenting continuation estimates as arena wins."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('docs/benchmarks/planning-budget-diagnosis-2026-10-04.png'))
    args = parser.parse_args()
    summary = json.loads((args.root/'summary.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colors = {'flat':'#777777', 'ismcts':'#137caa', 'rhea':'#bf6431'}
    for variant in ('flat', 'ismcts-original', 'ismcts-tuned', 'rhea-original', 'rhea-tuned'):
        rows = [(int(k.rsplit('-', 1)[1]), v) for k, v in summary['methods'].items()
                if k.rsplit('-', 1)[0] == variant]
        rows.sort()
        if not rows:
            continue
        style = '--' if variant.endswith('original') else '-'
        for ax, key, factor in zip(axes.flat,
            ('conditional_win_difference_vs_greedy', 'gap_to_sampled_best',
             'pairwise_seed_agreement', 'mean_seconds'), (100, 100, 100, 1)):
            ax.plot([n for n, _ in rows], [v[key]*factor for _, v in rows], style,
                    color=colors[variant.split('-')[0]], marker='o', label=variant)
    titles = ('Conditional win estimate minus greedy (percentage points)',
              'Gap to best sampled candidate (percentage points)',
              'Agreement between random seeds (%)', 'Mean decision time under concurrent load (seconds)')
    for ax, title in zip(axes.flat, titles):
        ax.set_xscale('log', base=2)
        ax.set_xticks([8, 32, 128, 512], ['8', '32', '128', '512'])
        ax.set_xlabel('Simulation budget')
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.18)
    axes[0, 0].axhline(0, color='black', lw=.8)
    axes[1, 0].set_ylim(0, 105)
    axes[1, 1].legend(fontsize=8)
    fig.suptitle('Sample-budget diagnosis: nine archived positions, three search seeds\n'
                 '128 independent terminal Builder worlds per candidate; not whole-game arena win rates', fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    print(args.output)


if __name__ == '__main__':
    main()
