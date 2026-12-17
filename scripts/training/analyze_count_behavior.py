"""Post-hoc descriptive all-Builder behavior from held-out default traces.

One complete trace per board, all seats observed. No retraining or selection.
Native paired action turns are distinguished from normal dice turns.
"""
from collections import Counter
import gzip
import json
import pickle
import numpy as np
from tune_player_count_builder import WORK,ROOT,native_game,benchmark,write


def replay(count,seed):
    name=f'eval-{count}-builder-default-{seed-646000000}-0'
    row=json.loads((WORK/'games'/(name+'.json')).read_text())
    with gzip.open(WORK/'games'/(name+'.pickle.gz'),'rb') as f:
        records=pickle.load(f)['records']
    game=benchmark.make_game(seed,count,0,'builder') if count<=4 else native_game(seed,count)
    counters=[Counter() for _ in range(count)]
    normal_ends=[[] for _ in range(count)]
    special_ends=[[] for _ in range(count)]
    for record in records:
        if count<=4:
            actor=game.state.color_to_index[record.action.color]
            action=benchmark.base.translate(game,record.action)
            hands=[benchmark.hand(game,p) for p in range(count)]
            special=False
            is_seven=action['type']=='roll' and sum(record.result)==7
        else:
            actor,action=record
            hands=[p.hand_count for p in game.players]
            special=game.special_turn
            is_seven=False
        kind=action['type']
        if kind=='roll':
            for p in range(count):
                counters[p]['rolls']+=1
                counters[p]['rolls_over7']+=hands[p]>7
                if p!=actor:
                    counters[p]['opponent_rolls']+=1
                    counters[p]['opponent_rolls_over7']+=hands[p]>7
        if kind=='discard':
            counters[actor]['discard_cards']+=(1 if count<=4 else sum(action['resources'].values()))
        if kind=='end_turn':
            (special_ends if special else normal_ends)[actor].append(hands[actor])
        if count<=4:
            a=record.action
            if a.action_type in (benchmark.base.AT.ROLL,benchmark.base.AT.BUY_DEVELOPMENT_CARD):
                a=a._replace(value=None)
            game.execute(a,action_record=record)
        else:
            game.act(actor,action)
            is_seven=kind=='roll' and sum(game.last_roll)==7
        if is_seven:
            for c in counters:
                c['sevens']+=1
    winner=(None if game.winning_color() is None else game.state.color_to_index[game.winning_color()]) if count<=4 else game.winner
    assert winner==row['winner']
    metrics=[]
    for p,c in enumerate(counters):
        first=normal_ends[p][:10]
        special_first=special_ends[p][:10]
        metrics.append(dict(
            normal_end_hand_first10=float(np.mean(first)) if first else 0.,
            normal_end_over7_first10=float(np.mean([h>7 for h in first])) if first else 0.,
            special_end_hand_first10=float(np.mean(special_first)) if special_first else None,
            discard_cards_per_normal_turn=c['discard_cards']/max(1,len(normal_ends[p])),
            discard_cards_per_action_turn=c['discard_cards']/max(1,len(normal_ends[p])+len(special_ends[p])),
            discard_cards_per_roll=c['discard_cards']/max(1,c['rolls']),
            discard_cards_per_seven=c['discard_cards']/max(1,c['sevens']),
            opponent_roll_exposure=c['opponent_rolls_over7']/max(1,c['opponent_rolls']),
            normal_turns=len(normal_ends[p]),special_turns=len(special_ends[p]),
            discard_cards=c['discard_cards'],rolls=c['rolls'],sevens=c['sevens']))
    return dict(count=count,seed=seed,players=metrics,decisions=len(records),
        layout_sha256=row['layout_sha256'])


def main():
    rows=[]
    for n in range(2,7):
        for seed in range(646000000,646000060):
            rows.append(replay(n,seed))
        print('behavior replay complete',n,flush=True)
    draws=np.random.default_rng(738).integers(0,60,(10000,60))
    summaries={}
    arrays={}
    for n in range(2,7):
        selected=[r for r in rows if r['count']==n]
        summaries[str(n)]={}
        for metric in selected[0]['players'][0]:
            if selected[0]['players'][0][metric] is None:
                continue
            values=np.array([np.mean([p[metric] for p in r['players']]) for r in selected])
            arrays[n,metric]=values
            summaries[str(n)][metric]=dict(mean=float(values.mean()),
                ci95=np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist())
    contrasts={}
    for a,b in ((3,4),(5,6)):
        contrasts[f'{b}p_minus_{a}p']={}
        for metric in summaries[str(a)]:
            if (b,metric) not in arrays:
                continue
            delta=arrays[b,metric]-arrays[a,metric]
            contrasts[f'{b}p_minus_{a}p'][metric]=dict(mean=float(delta.mean()),
                ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
    write(ROOT/'docs/benchmarks/player-count-behavior-followup-2026-10-05.json',dict(
        analysis='Post-hoc descriptive; same60 heldout boards per count; default policies only; all seats within each board averaged before bootstrap.',
        limitations=['No causal test of optimal hoarding.','5/6 uses a different host, larger map and paired turns.',
            'Per-seven rate still mixes hand growth, exposure and policy; not conditional loss given an exposed seven.',
            'Marginal exploratory95 intervals, no multiplicity correction.','First10 normal turns and full-game discard rates use different windows.'],
        summaries=summaries,contrasts=contrasts,unique_games=len(rows),replayed_actions=sum(r['decisions'] for r in rows),boards=rows))
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
