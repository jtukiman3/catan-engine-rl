#!/usr/bin/env python3
"""Verify and publish the completed bounded research-followup receipts."""
from pathlib import Path
import gzip,json,sys,hashlib
import experiment_research_followup as run
ROOT=Path(__file__).resolve().parents[2]
root=ROOT/'work/research-followup-20261005'
protocol=run.verify(root)
read=lambda name:json.loads((root/name).read_text())
audits={name:read(name+'.json') for name in ('common-audit','repair_eval-audit','train-audit','smoke-audit','diagnostic-audit','training-update-audit')}
assert [audits[n]['games'] for n in ('common-audit','repair_eval-audit','train-audit','smoke-audit','diagnostic-audit')]==[576,648,768,16,4]
assert audits['training-update-audit']['updates']==24
freeze=read('evaluation-freeze.json')
for arm,h in freeze.items():
 cfg=read(f'final-{arm}.json');assert hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()==h
rows=read('common-rows.json')+read('repair_eval-rows.json')
for path in root.glob('train-*/batch-*/update.json'):rows.extend(json.loads(path.read_text())['games'])
assert len(rows)==1992 and all(r['outcome']=='completed' for r in rows)
for row in rows:assert run.digest(row['artifact'])==row['sha256']
diagnostic=read('diagnostic-summary.json');dp=read('diagnostic-protocol.json')
assert run.digest(root/'diagnostic-source.py')==dp['script_sha256']
cases=[json.loads(p.read_text()) for p in (root/'diagnostic').glob('case-*.json')]
result=dict(experiment='A26',date='2026-10-05',protocol=protocol,protocol_sha256=run.digest(root/'protocol.json'),
 common=read('common-summary.json'),rl_continuation=read('repair_eval-summary.json'),training_coverage=read('training-coverage.json'),
 diagnostic=diagnostic,diagnostic_protocol=dp,audits=audits,
 totals=dict(competitive_evaluation_games=1224,training_games=768,smoke_games=16,diagnostic_collection_games=4,full_games_replayed=2012,
             short_diagnostic_simulations=sum(x['simulations'] for c in cases for x in c['runs']),
             terminal_diagnostic_continuations=sum(len(x['outcomes'])+x['caps'] for c in cases for x in c['references'])),
 limitations=['Common arena has eight board clusters; repair evaluation has twelve. Bootstrap is conditional on three fixed training replicas.',
              'Whole-policy panel includes different non-action handling: RL random fallback versus Builder tactics. It is not an algorithm-only comparison.',
              'RL study is 128-game warm-start continuation per condition/replica, not training from scratch. Combined repairs are not separately identified; Monopoly is rare.',
              'Opponent panels remain Builder-family policies; mixed panel keeps a fixed cyclic rival order. Not every opponent permutation or human style was tested.',
              'MCTS/RHEA use soft wall-clock budgets; native traces reproduce, but rerunning timed policy search need not choose identical moves.',
              'Search diagnosis uses four boards, fixed two seeds, approximate beliefs, truncated heuristic rollouts and eight terminal worlds/candidate. No optimal-action oracle.',
              'Base3 only,10VP,no domestic trades. No Seafarers/Cities & Knights or human-strength claim.'],
 decision='Stop at registered screening budget. No search arena after failed allocation gate. Preserve Builder playable integration/defaults. Cheap BuildSearch/repaired policies remain practical leads; RL feature repair is positive but inconclusive; no broader algorithm superiority claim.')
out=ROOT/'docs/benchmarks/research-followup-2026-10-05.json';run.write(out,result)
print(json.dumps({'artifact':str(out),'totals':result['totals'],'audit_policy_actions':audits['repair_eval-audit']['policy_actions']+audits['train-audit']['policy_actions']},indent=2))
