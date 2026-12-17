#!/usr/bin/env python3
"""Describe information lost by the frozen actor's action representation."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from experiment_online_rl import configure,write
import critic_rl
import menu_rl

ROOT=Path(__file__).resolve().parents[2]


def main():
    root=ROOT/'work/action-feature-diagnosis-20261004';root.mkdir(exist_ok=True)
    counts=dict(decisions=0,aliased_menus=0,selected_alias=0,monopoly_menus=0,monopoly_choices=0)
    bykind=Counter()
    for path in sorted((ROOT/'work/menu-rl-20261004').glob('combo-*/batch-*/games/*.gz')):
        payload=json.loads(gzip.decompress(path.read_bytes()))
        for d in payload['decisions']:
            keys=[tuple(x) for x in d['x']];groups=Counter(keys);counts['decisions']+=1
            counts['aliased_menus']+=len(groups)<len(keys);counts['selected_alias']+=groups[keys[d['action']]]>1
            for key,n in groups.items():
                if n>1:
                    kind=critic_rl.KINDS[int(np.argmax(key[-len(critic_rl.KINDS):]))];bykind[kind]+=1
            idx=[i for i,x in enumerate(d['x']) if x[-1]==1.]
            if len(idx)>1:
                assert len({keys[i] for i in idx})==1
                assert max(d['old'][i] for i in idx)-min(d['old'][i] for i in idx)<1e-14
                counts['monopoly_menus']+=1;counts['monopoly_choices']+=len(idx)
    configure(ROOT/'work/menu-rl-20261004/source')
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.rust_backend import RustGame
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    phi=PhiModel.load(ROOT/'work/menu-rl-20261004/source/src/catan_engine/phi_model.json')
    env,_=setup(dict(board=61001,players=3,seat=-1,repeat=0,max_steps=5000),phi);g=env.game;g.phase,g.current_player,g.acting_players='action',0,[0]
    for player in g.players:
        for r in Resource:g.bank[r]+=player.resources[r];player.resources[r]=0
    for seat,name,n in [(0,'GRAIN',1),(1,'ORE',5),(2,'ORE',4),(1,'BRICK',2)]:
        r=Resource[name];g.players[seat].resources[r]=n;g.bank[r]-=n
    g.development_deck.remove('MONOPOLY');g.players[0].development.append('MONOPOLY')
    game=RustGame(g);obs=observe(game,0,1);p=Position.from_observation(obs)
    candidates,_=menu_rl.menu(p,obs['action_templates'],'combo');x=critic_rl.actor_matrix(candidates)
    indices=[i for i,c in enumerate(candidates) if c['kind']=='MONOPOLY'];assert len(indices)==5
    assert len({tuple(x[i]) for i in indices})==1
    fixtures=[];corrected=[]
    for i in indices:
        action=candidates[i]['actions'][0];resource=action['resource'];payout=19-p.bank[resource]-p.hand[resource]
        branch=from_state(json.loads(game.native.state()));apply(branch,0,action)
        after=Position.from_observation(observe(branch,0,2));known=p.after(action)
        assert after.hand==known.hand and after.hand[resource]-p.hand[resource]==payout
        # Compare only the actor's known own/public fields; per-opponent hand
        # counts after Monopoly cannot be recovered from the aggregate alone.
        assert critic_rl.raw_features(after.feature_values())==critic_rl.raw_features(known.feature_values())
        corrected.append(tuple(critic_rl.raw_features(known.feature_values())))
        fixtures.append(dict(resource=resource,publicly_deduced_payout=payout,native_payout=after.hand[resource]-p.hand[resource]))
    result=dict(scope='Descriptive diagnosis of frozen A18 combination training logs. Constructed native fixture checks representation, not training or strength.',counts=counts,aliased_groups_by_kind=dict(bykind),fixture=fixtures,old_monopoly_feature_vectors=1,known_effect_feature_vectors=len(set(corrected)),conclusion='All exposed Monopoly parameters have identical frozen actor vectors, so no fitted weights can prefer one resource at a fixed state. The public bank and own hand reveal total payout exactly in Base. This limitation is established; its effect on total win rate is not isolated.')
    write(root/'summary.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
