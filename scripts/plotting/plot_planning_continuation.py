#!/usr/bin/env python3
"""Show replicated root/full contrasts separately from exploratory Builder context."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pooled',type=Path,default=Path('docs/benchmarks/planning-continuation-pooled-2026-10-04.json'))
    parser.add_argument('--context',type=Path,default=Path('work/planning-continuation-builder-controls-20261004/summary.json'))
    parser.add_argument('--output',type=Path,default=Path('docs/benchmarks/planning-continuation-2026-10-04.png'))
    args=parser.parse_args()
    pooled=json.loads(args.pooled.read_text());context=json.loads(args.context.read_text())
    if any(p['caps'] or p['errors'] or not p['complete_boards'] for p in context['panels'].values()):
        raise ValueError('Use JSON bounds for capped or incomplete outcomes.')
    labels={'builder_context':'Builder control', 'flat':'Flat MC', 'ismcts-full':'MCTS: full tree',
            'ismcts-root':'MCTS: current move', 'rhea-full':'RHEA: sequences', 'rhea-root':'RHEA: current move'}
    colors={'builder_context':'#777777','flat':'#a4adb7','ismcts-full':'#87b7ca',
            'ismcts-root':'#137caa','rhea-full':'#dab09b','rhea-root':'#bf6431'}
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained',gridspec_kw={'height_ratios':[1.5,1]})
    for col,(panel,title) in enumerate((('primary','Against two Builders'),('transfer','Against two BuildSearch bots'))):
        p=pooled['panels'][panel];c=context['panels'][panel];ax=axes[0,col]
        for i,(arm,label) in enumerate(labels.items()):
            row=c['rates'][arm];rate=100*row['rate']
            ax.barh(i,rate,color=colors[arm]);ax.text(rate+1,i,f"{row['wins']}/{row['games']}",va='center',fontsize=10)
        ax.set_yticks(range(len(labels)),list(labels.values()),fontsize=10);ax.invert_yaxis()
        ax.set_xlim(0,70);ax.set_xlabel('Win rate (%)')
        ax.set_title(f"{title}\n{c['complete_boards']} complete board clusters",loc='left',fontweight='bold')
        ax=axes[1,col];ax.axvline(0,color='gray',lw=.8)
        comparisons=[('MCTS: current minus full',p['comparisons']['ismcts-root_minus_ismcts-full'],'#137caa','-'),
                     ('RHEA: current minus full',p['comparisons']['rhea-root_minus_rhea-full'],'#bf6431','-'),
                     ('RHEA current minus Builder*',c['comparisons']['rhea-root_minus_builder'],'#777777','--')]
        for i,(label,row,color,style) in enumerate(comparisons):
            lo,hi=[100*x for x in row['ci95']];point=100*row['difference']
            ax.plot([lo,hi],[i,i],style,color=color,lw=2.5)
            ax.scatter([point],[i],color=color,s=35)
            ax.annotate(f'{point:+.1f} [{lo:+.1f}, {hi:+.1f}]',(point,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
        ax.set_yticks(range(3),[x[0] for x in comparisons],fontsize=9);ax.set_ylim(-.5,2.6)
        ax.set_xlabel('Percentage-point difference; 95% paired board-bootstrap interval')
    fig.suptitle('Optimizing only the current move: two fresh-board waves\n'
                 'Search budget 0.5s per decision; *Builder context added after first-wave results',fontsize=15)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=170)
    print(args.output)


if __name__=='__main__':
    main()
