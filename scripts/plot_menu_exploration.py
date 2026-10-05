#!/usr/bin/env python3
"""Plot registered menu-RL contrasts and conditional board uncertainty."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--menu',type=Path,required=True);p.add_argument('--balanced',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();menu=json.loads(a.menu.read_text())
    rows=[('A18: wide − small',menu,'wide_minus_small'),('A18: combinations − small',menu,'combo_minus_small')]
    if a.balanced:
        data=json.loads(a.balanced.read_text())
        rows.extend([('A19: balancing, Builder training',data,'balanced_builder_minus_flat_builder'),
                     ('A19: self-play, flat sampling',data,'flat_selfplay_minus_flat_builder'),
                     ('A19: balancing + self-play',data,'balanced_selfplay_minus_flat_builder')])
    fig,axes=plt.subplots(1,2,figsize=(12,3+len(rows)*.42),sharex=True,sharey=True)
    for ax,panel in zip(axes,['primary','transfer']):
        for y,(label,data,key) in enumerate(rows):
            c=data['panels'][panel]['comparisons'][key];lo,hi=[100*x for x in c['ci95']]
            ax.plot([lo,hi],[y,y],color='#176b87',linewidth=3)
            if c['difference'] is not None:ax.plot(100*c['difference'],y,'o',color='#176b87')
        ax.axvline(0,color='#999',linestyle='--');ax.grid(axis='x',alpha=.2)
        ax.set_title('Held-out Builder games' if panel=='primary' else 'Exploratory transfer: search')
        ax.set_xlabel('Win-rate difference (percentage points)');ax.spines[['top','right']].set_visible(False);ax.set_ylim(len(rows)-.4,-.6)
    axes[0].set_yticks(range(len(rows)),[r[0] for r in rows])
    fig.suptitle('Learning with expanded Catan choices')
    fig.text(.5,.025,'95% paired whole-board bootstrap intervals, conditional on three trained replicas.\nEach contrast uses its own matched controls; different experiments use distinct boards.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.94));a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170);plt.close(fig)


if __name__=='__main__':main()
