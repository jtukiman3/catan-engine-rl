#!/usr/bin/env python3
"""Plot the preregistered critic comparison, without selecting checkpoints."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();data=json.loads(args.summary.read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True,sharex=True)
    names=['critic_minus_scalar','critic_minus_initial','scalar_minus_initial',
           'critic-17_minus_scalar-17','critic-31_minus_scalar-31','critic-53_minus_scalar-53']
    labels=['Critic − scalar (mean)','Critic − initial','Scalar − initial',
            'Critic − scalar, seed 17','Critic − scalar, seed 31','Critic − scalar, seed 53']
    for ax,panel in zip(axes,['primary','transfer']):
        p=data['panels'][panel]
        for y,name in enumerate(names):
            c=p['comparisons'][name];lo,hi=[100*x for x in c['ci95']]
            color='#176b87' if y==0 else '#777777'
            ax.plot([lo,hi],[y,y],color=color,linewidth=2)
            if c['difference'] is not None:ax.plot(100*c['difference'],y,'o',color=color)
        ax.axvline(0,color='#999999',linestyle='--',linewidth=1)
        ax.set_title(('Primary: Builder' if panel=='primary' else 'Transfer: held-out search')+f"\n{p['boards']} independent boards")
        ax.set_xlabel('Win-rate difference (percentage points)')
        ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(labels)),labels);axes[0].invert_yaxis()
    fig.suptitle('Learned-only actor: does a positional critic help?',fontsize=14)
    fig.text(.5,.02,'95% paired whole-board bootstrap intervals, conditional on fitted policies.\n'
             'Primary comparison: mean critic minus mean scalar against Builder.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94));args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170);plt.close(fig)


if __name__=='__main__':main()
