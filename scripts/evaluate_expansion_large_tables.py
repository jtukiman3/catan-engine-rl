"""Five/six-player transfer screen; repaired Builder rivals, no fitting."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import evaluate_expansion_win_repair as runner

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'work/expansion-large-tables-20261005'


def initialize():
    runner.initialize('repaired')  # Use the already-frozen A30 repaired snapshot.
    runner.OUT=OUT
    runner.OldBuilder=runner.m.ExpansionBuilder  # Explicitly all repaired rivals.


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'repaired').mkdir(exist_ok=True)
    source_protocol=json.loads((runner.OUT/'protocol.json').read_text())
    for name,digest in source_protocol['sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    tasks=[]
    for n in (5,6):
        for index,scenario in enumerate(('base','new-shores','four-islands','through-the-desert','fog-islands')):
            for ck in (False,True):
                mode='cities_knights' if scenario=='base' else 'combined' if ck else 'seafarers'
                arms=['builder'] if scenario=='base' and not ck else ['builder','ppo-17','ppo-31','ppo-53']
                seed=94000000+n*100000+index*1000+int(ck)*100
                for seat in range(n):
                    for arm in arms:
                        tasks.append(dict(players=n,scenario=scenario,ck=ck,mode=mode,seed=seed,seat=seat,arm=arm,variant='repaired'))
    protocol=dict(tasks=tasks,source_protocol='work/expansion-win-repair-20261005/protocol.json',
        sources=source_protocol['sources'],runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One fresh board/chance seed per scenario/ruleset/player count; every seat. Coverage and exploratory transfer screen, not a strength estimate.',
        opponents='All opponents are repaired untrained ExpansionBuilder; Builder control uses the same policy in all seats.',
        ppo='All three four-player final checkpoints used unchanged, pooled equally. Five/six-player and other-map use are transfer, not trained five/six-player agents.',
        rules='Engine default paired turns for five/six players, domestic trade disabled, 3000-action cap.',
        exclusions='Oceania has no five/six-player map. Current construction-search simulator supports only three/four players. Plain Base uses ExpansionBuilder only, not original Base Builder.',training='None')
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
    else:protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    rows=[]
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for i,row in enumerate(pool.map(runner.job,tasks),1):
            rows.append(row)
            if i%25==0 or i==len(tasks):print(i,'/',len(tasks),flush=True)
    grouped=defaultdict(list)
    for row in rows:
        key=(row['players'],row['scenario'],row['ck'],'ppo' if row['arm'].startswith('ppo') else 'builder')
        grouped[key].append(row)
    results=[]
    for (n,scenario,ck,method),games in sorted(grouped.items()):
        wins=sum(g['win'] for g in games);caps=sum(g['truncated'] for g in games)
        results.append(dict(players=n,scenario=scenario,cities_knights=ck,method=method,games=len(games),wins=wins,caps=caps,
            win_rate=wins/len(games),win_bounds=[wins/len(games),(wins+caps)/len(games)]))
    report={k:v for k,v in protocol.items() if k not in ('tasks','sources')}
    report.update(games=len(rows),replay_verified=sum(r['replay_verified'] for r in rows),capped_games=sum(r['truncated'] for r in rows),results=results)
    dest=ROOT/'docs/benchmarks/expansion-large-tables-2026-10-05.json'
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    for r in results:print(r['players'],r['scenario'],r['cities_knights'],r['method'],r['wins'],'/',r['games'],'caps',r['caps'])


if __name__=='__main__':main()
