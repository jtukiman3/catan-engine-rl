#!/usr/bin/env python3
"""Registered contrasts across the three-hour engine-learning session."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    specs=[('A18: expanded combinations − small menu','menu-rl-20261004','combo_minus_small'),
           ('A19: balanced self-play − flat Builder training','balanced-rl-20261004','balanced_selfplay_minus_flat_builder'),
           ('A21b: information-set tree − flat search','information-search-main-20261004','ismcts_minus_flat'),
           ('A24: greedy − sampled learned choices','deployment-rl-20261004','combo-greedy_minus_combo-sampled'),
           ('A19b: greedy − sampled balanced self-play','balanced-deployment-20261004','balanced_selfplay-greedy_minus_balanced_selfplay-sampled')]
    rows=[(label,json.loads((root/'work'/folder/'summary.json').read_text()),key) for label,folder,key in specs]
    fig,axes=plt.subplots(1,2,figsize=(12,5.8),sharex=True,sharey=True)
    for ax,panel in zip(axes,('primary','transfer')):
        for y,(label,data,key) in enumerate(rows):
            c=data['panels'][panel]['comparisons'][key];lo,hi=[100*x for x in c['ci95']]
            ax.plot([lo,hi],[y,y],color='#176b87',linewidth=3)
            if c['difference'] is not None:ax.plot(100*c['difference'],y,'o',color='#176b87')
        ax.axvline(0,color='#999',linestyle='--');ax.grid(axis='x',alpha=.2)
        ax.set_title('Registered primary: Builder' if panel=='primary' else 'Exploratory transfer: search')
        ax.set_xlabel('Win-rate difference (percentage points)');ax.spines[['top','right']].set_visible(False);ax.set_ylim(len(rows)-.4,-.6)
    axes[0].set_yticks(range(len(rows)),[r[0] for r in rows])
    fig.suptitle('What helped in fresh Catan engine games?')
    fig.text(.5,.025,'95% paired whole-board bootstrap intervals. Each row has its own matched control and distinct boards.\nTraining studies retain three fitted replicas; search uses one fixed algorithm. These are not direct rankings between studies.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.94));a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170);plt.close(fig)


if __name__=='__main__':main()
