#!/usr/bin/env python3
"""Primary registered contrasts from the two-hour engine-RL exploration."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('value_report',type=Path);p.add_argument('parameter_report',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    rows=[('Wider vs small value menu',json.loads(a.value_report.read_text()),'value64_minus_value6'),
          ('Parameter search vs PPO',json.loads(a.parameter_report.read_text()),'ars_minus_ppo')]
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharex=True,sharey=True)
    for ax,panel in zip(axes,['primary','transfer']):
        for y,(label,data,key) in enumerate(rows):
            c=data['panels'][panel]['comparisons'][key]
            lo,hi=[100*x for x in c['ci95']]
            ax.plot([lo,hi],[y,y],color='#176b87',linewidth=3)
            if c['difference'] is not None:ax.plot(100*c['difference'],y,'o',color='#176b87')
        ax.axvline(0,color='#999',linestyle='--');ax.grid(axis='x',alpha=.2)
        ax.set_title('Primary: Builder' if panel=='primary' else 'Exploratory transfer: search')
        ax.set_xlabel('Win-rate difference (percentage points)')
        ax.spines[['top','right']].set_visible(False);ax.set_ylim(1.6,-.6)
    axes[0].set_yticks([0,1],[r[0] for r in rows])
    fig.suptitle('Learning from actual Catan engine games')
    fig.text(.5,.025,'95% paired whole-board bootstrap intervals; conditional on three fitted replicates.\nDifferent registered boards and budgets across studies; compare each row to zero.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.92));a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=170);plt.close(fig)


if __name__=='__main__':main()
