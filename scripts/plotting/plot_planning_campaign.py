#!/usr/bin/env python3
"""Standalone figures separating factorial development from held-out outcomes."""
import argparse
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,default=Path('docs/benchmarks/planning-campaign-2026-10-04.png'))
    args=parser.parse_args();root=args.root
    selection=json.loads((root/'selection.json').read_text());report=json.loads((root/'summary.json').read_text())
    if any(p['caps'] or p['errors'] or not p['complete_boards'] for p in report['panels'].values()):
        raise ValueError('Figure requires uncapped complete outcomes; use JSON bounds for incomplete outcomes.')
    rank={r['arm']:r for r in selection['ranking']}
    methods=('flat','ismcts','rhea');cols=[]
    for menu in ('small','builder'):
        for objective in ('own','relative'):
            for horizon in (2,4):
                for budget in (.5,2.):cols.append((menu,objective,horizon,budget))
    values=np.array([[rank[f'{m}-{menu}-{o}-h{h}-s{b:g}']['wins']/rank[f'{m}-{menu}-{o}-h{h}-s{b:g}']['games'] for menu,o,h,b in cols] for m in methods])
    fig=plt.figure(figsize=(15,11),layout='constrained');grid=fig.add_gridspec(3,2,height_ratios=(1.3,2,1.6))
    ax=fig.add_subplot(grid[0,:]);im=ax.imshow(values,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_yticks(range(3),['Flat MC','MCTS, lower exploration','RHEA, active mutation'])
    labels=[f'{menu}\n{o}\nh{h}, {b:g}s' for menu,o,h,b in cols]
    ax.set_xticks(range(len(cols)),labels,fontsize=8)
    for i,m in enumerate(methods):
        for j,(menu,o,h,b) in enumerate(cols):
            r=rank[f'{m}-{menu}-{o}-h{h}-s{b:g}'];ax.text(j,i,f"{r['wins']}/{r['games']}",ha='center',va='center',fontsize=9,color='white' if values[i,j]>.6 else 'black')
    ax.set_title('Development grid — used for selection, not confirmation',loc='left',fontweight='bold')
    fig.colorbar(im,ax=ax,shrink=.6,label='Development win rate')
    labels={'builder':'Builder','heuristic':'Small-menu greedy','heuristic_builder':'Augmented-menu greedy','original_flat':'Original flat MC','selected_flat':'Selected flat MC','original_ismcts':'Original MCTS','selected_ismcts':'Selected MCTS','original_rhea':'Original RHEA','selected_rhea':'Selected RHEA'}
    order=list(labels)
    for col,(panel,title) in enumerate((('primary','Against two Builders'),('transfer','Against two existing search bots'))):
        result=report['panels'][panel];rates=result['rates'];arms=[a for a in order if a in rates]
        ax=fig.add_subplot(grid[1,col]);y=np.arange(len(arms));x=[100*rates[a]['rate'] if rates[a]['rate'] is not None else np.nan for a in arms]
        ax.barh(y,x,color=['#167d8d' if a.startswith('selected') else '#a4adb7' for a in arms]);ax.invert_yaxis()
        ax.set_yticks(y,[labels[a] for a in arms],fontsize=9);ax.set_xlim(0,100);ax.set_xlabel('Held-out win rate (%)')
        for yy,a,xx in zip(y,arms,x):ax.text(xx+1,yy,f"{rates[a]['wins']}/{rates[a]['games']}",va='center',fontsize=9)
        ax.set_title(f"{title}\n{result['complete_boards']} complete board clusters",loc='left',fontweight='bold')
        ax=fig.add_subplot(grid[2,col]);ax.axvline(0,color='gray',lw=1)
        for i,m in enumerate(methods):
            c=result['comparisons'][f'selected_{m}_minus_original_{m}'];lo,hi=[100*v for v in c['ci95']];point=100*c['difference']
            ax.plot([lo,hi],[i,i],lw=3,color='#167d8d');ax.scatter([point],[i],color='#167d8d',s=40)
            ax.annotate(f'{point:+.1f} [{lo:+.1f}, {hi:+.1f}]',(point,i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
        ax.set_yticks(range(3),['Flat MC','MCTS','RHEA']);ax.set_ylim(-.6,2.6);ax.set_xlabel('Selected minus original, percentage points\n95% paired board-bootstrap interval; matched decision budgets')
    fig.suptitle('MCTS / RHEA: three-hour experimental campaign\nHeld-out budgets: MCTS 2s; flat MC / RHEA 0.5s per decision',fontsize=16)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=160);plt.close(fig)
    print(args.output)


if __name__=='__main__':main()
