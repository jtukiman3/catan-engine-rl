#!/usr/bin/env python3
"""Descriptive focal-player behavior; action frequencies are not causal effects."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();groups=defaultdict(list)
    for root in args.roots:
        for panel in ('primary','transfer'):
            for directory in (panel,f'builder_{panel}'):
                for file in (root/directory).glob('*.gz'):
                    data=json.loads(gzip.decompress(file.read_bytes()));row=data['summary']
                    actions=Counter(a['type'] for seat,a in data['trace'] if seat==row['seat'])
                    groups[panel,row['arm']].append((row,actions))
    result=dict(scope='Descriptive frequencies in actual focal-player traces, not causal attribution; different policies reach different states and game lengths.',panels={})
    for (panel,arm),games in sorted(groups.items()):
        counts=Counter()
        for _,actions in games:
            counts.update(actions)
        rolls=counts['roll']
        result['panels'].setdefault(panel,{})[arm]=dict(games=len(games),
            wins=sum(r['won'] for r,_ in games),own_turns=rolls,
            mean_own_turns=rolls/len(games),development_purchases=counts['buy_development'],
            development_purchases_per_own_turn=counts['buy_development']/rolls if rolls else None,
            mean_development_purchases=counts['buy_development']/len(games),
            card_plays=counts['play_development'],mean_card_plays=counts['play_development']/len(games),
            action_counts=dict(counts))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
