#!/usr/bin/env python3
"""Render the frozen online-RL evaluation; this script never selects policies."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    labels = ['Trained mean − starting policy', 'Trained mean − hand heuristic',
              'Starting policy − hand heuristic', 'Training seed 17 − start',
              'Training seed 31 − start', 'Training seed 53 − start']
    names = ['final_mean_minus_initial', 'final_mean_minus_hand', 'initial_minus_hand',
             'final-17_minus_initial', 'final-31_minus_initial', 'final-53_minus_initial']
    for ax, panel in zip(axes, ['primary', 'transfer']):
        group = data['panels'][panel]
        for y, name in enumerate(names):
            c = group['comparisons'][name]
            lo, hi = [v*100 for v in c['ci95']]
            color = '#176b87' if y == 0 else '#777777'
            ax.plot([lo,hi],[y,y], color=color, linewidth=2)
            if c['difference'] is not None:
                ax.plot(c['difference']*100,y,'o',color=color,markersize=6)
        ax.axvline(0,color='#999999',linestyle='--',linewidth=1)
        ax.set_title(('Primary: Builder' if panel == 'primary' else 'Transfer: held-out search')+
                     f"\n{group['independent_boards']} independent boards")
        ax.set_xlabel('Win-rate difference (percentage points)')
        ax.grid(axis='x',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].invert_yaxis()
    fig.suptitle('Online engine-interaction RL: frozen evaluation',fontsize=14)
    fig.text(.5,.015,'95% paired whole-board bootstrap intervals; conditional on three trained checkpoints.\n'
             'Only trained mean versus starting policy in the Builder panel is the primary comparison.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
