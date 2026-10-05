"""Audit paired trajectories and report the fixed immediate-win screen."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'work/expansion-win-repair-20261005'


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,digest in protocol['sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    rows={}
    for variant in protocol['variants']:
        paths=sorted((OUT/variant).glob('*.json.gz'))
        assert len(paths)==len(protocol['tasks']),(variant,len(paths))
        rows[variant]={}
        for path in paths:
            row=json.loads(gzip.decompress(path.read_bytes()))
            assert row['variant']==variant and row['replay_verified']
            key=tuple(row[k] for k in ('players','scenario','ck','seed','seat','arm'))
            assert key not in rows[variant]
            rows[variant][key]=row
        expected={tuple(t[k] for k in ('players','scenario','ck','seed','seat','arm')) for t in protocol['tasks']}
        assert set(rows[variant])==expected
    grouped=defaultdict(lambda:dict(old=Counter(),repaired=Counter(),flips=Counter()))
    paired_audit=Counter()
    for key,old in rows['old'].items():
        new=rows['repaired'][key]
        n,scenario,ck,seed,seat,arm=key
        family='ppo' if arm.startswith('ppo-') else arm
        group=grouped[(n,scenario,ck,family)]
        for variant,row in [('old',old),('repaired',new)]:
            group[variant]['games']+=1
            group[variant]['wins']+=row['win']
            group[variant]['caps']+=row['truncated']
        if not old['truncated'] and not new['truncated']:
            group['flips']['gained']+=int(not old['win'] and new['win'])
            group['flips']['lost']+=int(old['win'] and not new['win'])
        first=next((i for i,(a,b) in enumerate(zip(old['trace'],new['trace'])) if a!=b),None)
        if family in ('builder','ppo'):
            paired_audit['builder_ppo_pairs']+=1
            assert not (old['win'] and not new['win']),(key,'lost previous win')
            if first is None:
                assert old['trace']==new['trace'],(key,'unexplained truncation')
            else:
                assert first==len(new['trace'])-1 and new['win'] and new['trace'][first][0]==seat,(key,'nonwinning divergence')
                paired_audit['first_divergence_is_terminal_win']+=1
        if first is not None:paired_audit['all_changed_pairs']+=1
    results=[]
    for (n,scenario,ck,family),data in sorted(grouped.items()):
        row=dict(players=n,scenario=scenario,cities_knights=ck,method=family,**data)
        for variant in ('old','repaired'):
            d=row[variant]
            d['win_rate']=d['wins']/d['games']
            d['win_bounds']=[d['wins']/d['games'],(d['wins']+d['caps'])/d['games']]
        row['delta_pp']=100*(row['repaired']['win_rate']-row['old']['win_rate'])
        results.append(row)
    report=dict(scope=protocol['scope'],games=sum(len(r) for r in rows.values()),
                replay_verified=sum(r['replay_verified'] for v in rows.values() for r in v.values()),
                capped_games=sum(r['truncated'] for v in rows.values() for r in v.values()),
                opponents=protocol['opponents'],two_players=protocol['two_players'],ppo=protocol['ppo'],
                search=protocol['search'],plain_base=protocol['plain_base'],paired_audit=paired_audit,results=results)
    dest=ROOT/'docs/benchmarks/expansion-win-repair-screen-2026-10-05.json'
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    for row in results:
        if row['scenario']=='new-shores' or row['scenario']=='base' and row['cities_knights']:
            print(row['players'],row['scenario'],row['cities_knights'],row['method'],
                  f"{row['old']['wins']}/{row['old']['games']} -> {row['repaired']['wins']}/{row['repaired']['games']}",dict(row['flips']))


if __name__=='__main__':main()
