"""Research expansion PPO and same-turn UCT; never accepts a live game state."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from catan_engine.seafarers_maps import Port
import hashlib
import json
import math
import random

import numpy as np
from catan_engine.expansion_builder import ExpansionBuilder, _Context, DEFAULT_WEIGHTS
from catan_engine.seafarers import SeafarersGame
from catan_engine.model import Building, BuildingKind, Route, RouteKind, Knight, KnightLevel, Resource, Commodity, Hex, Terrain
from catan_engine.rust_backend import RustGame
from online_rl import probabilities
from catan_engine.expansion_tactics import immediate_win

TYPES = ('end_turn', 'build_city', 'build_settlement', 'build_route', 'maritime_trade',
         'build_knight', 'activate_knight', 'promote_knight', 'improve_city', 'build_wall',
         'buy_development', 'play_development', 'play_progress', 'move_ship', 'move_knight',
         'displace_knight', 'chase_token', 'commercial_harbor_offer')
FEATURES = ('builder_score', *TYPES, 'production', 'route_quality', 'ship',
            'science', 'trade', 'politics', 'hand_size', 'defense_deficit', 'score_gap')
INITIAL = [1.] + [0.] * (len(FEATURES)-1)
SAFE = {'build_city','build_settlement','build_route','maritime_trade',
        'build_knight','activate_knight','improve_city','build_wall','end_turn'}


def signature(a):
    return json.dumps(a, sort_keys=True)


def observe(game, seat):
    view = game.agent_view(seat)
    return dict(view=view, action_templates=view.pop('legal_actions'))


def clone(game):
    result = object.__new__(RustGame)
    result.native = game.native.duplicate()
    result._status = result.native.status()
    return result


def menu(obs, safe=False, limit=4):
    context = _Context(obs, DEFAULT_WEIGHTS)
    families = {}
    for a in obs['action_templates']:
        if a['type'] in ('propose_trade','accept_trade') or safe and a['type'] not in SAFE:
            continue
        key = a.get('card', a['type'])
        families.setdefault(key, []).append(a)
    actions=[]
    for family, choices in sorted(families.items()):
        ranked = sorted(choices, key=lambda a: (-context.score(a), signature(a)))
        picked = ranked[:2]
        remaining = sorted(ranked[2:], key=lambda a: hashlib.sha256(signature(a).encode()).digest())
        actions.extend(picked + remaining[:max(0,limit-len(picked))])
    winning = immediate_win(obs)
    if winning is not None and winning not in actions and (not safe or winning["type"] in SAFE):
        actions.append(winning)
    x=[]
    for a in actions:
        t=a['type']; vertex=a.get('vertex'); gap=context.view['players'][context.seat]['score']-max(
            p['score'] for p in context.view['players'] if p['id']!=context.seat)
        x.append([context.score(a)/2, *[float(t==k) for k in TYPES],
                  context.production.get(vertex,0)/12,
                  context.route_value(a['edge'], a['kind']) if t=='build_route' else 0,
                  float(a.get('kind')=='SHIP'), *[float(a.get('track')==track) for track in ('SCIENCE','TRADE','POLITICS')],
                  sum(context.hand.values())/15 * (t=='end_turn'),
                  max(0,context.cities-context.defense) * (t in ('build_knight','activate_knight','promote_knight')),
                  gap/5 * (t=='end_turn')])
    counts=Counter(a.get('card',a['type']) for a in actions)
    base=np.array([-math.log(counts[a.get('card',a['type'])]) for a in actions])
    return actions, np.clip(np.asarray(x,float),-10,10), base


class PPOPolicy(ExpansionBuilder):
    def __init__(self, seed, weights=None, collect=False, greedy=False):
        super().__init__(seed)
        self.actor=np.asarray(INITIAL if weights is None else weights,float)
        if self.actor.shape!=(len(FEATURES),) or not np.isfinite(self.actor).all():
            raise ValueError('invalid expansion actor')
        self.sampler=np.random.default_rng(seed);self.collect=collect;self.greedy=greedy;self.decisions=[]

    def choose_action(self,obs):
        winning=immediate_win(obs)
        if winning is not None:return winning
        if obs['view']['phase']!='action':return super().choose_action(obs)
        actions,x,base=menu(obs)
        p=probabilities(x,base,self.actor)
        if self.greedy:
            logits=base+x@self.actor
            selected=int(self.sampler.choice(np.flatnonzero(np.isclose(logits,logits.max(),rtol=0,atol=1e-10))))
        else:selected=int(self.sampler.choice(len(actions),p=p))
        if self.collect and len(actions)>1:
            self.decisions.append(dict(x=x.tolist(),base=base.tolist(),old=p.tolist(),action=selected))
        return deepcopy(actions[selected])


def public_simulator(obs):
    """Only deterministic own-turn construction. Unknown hands remain empty.

    This is not a determinization or a world model for chance/opponent turns.
    No card play, draws, ship moves, knight moves/promotions, fog or end-turn
    transition may be applied by this planner. Knight cooldowns are irrelevant
    to the permitted build/activate operations. Root action equality is checked.
    """
    v=obs['view'];p=v['you']['id'];ck='cities_knights' in v['expansions']
    if v['phase']!='action' or v['scenario']['id'] not in ('base','new-shores') or len(v['players']) not in (3,4):
        raise ValueError('pilot supports own action phase on Base/New Shores, three or four players')
    g=SeafarersGame(v['scenario']['id'],len(v['players']),seed=0,cities_knights=ck,domestic_trade=False)
    if any(h['terrain']!=g.layout['hexes'][key]['terrain'] or h['vertices']!=g.layout['hexes'][key]['vertices'] for key,h in v['layout']['hexes'].items()) or v['options']['random_desert'] or v['options']['random_start']:
        raise ValueError('pilot requires registered fixed layout')
    ports=tuple(Port(row['id'],tuple(row['vertices']),row['ratio'],Resource[row['resource'].upper()] if row['resource'] else None) for row in v['layout']['ports'])
    g.scenario=replace(g.scenario,ports=ports,layout=deepcopy(v['layout']))
    g.layout=deepcopy(v['layout'])
    g.board.hexes={key:Hex(key,Terrain[h['terrain'].upper()],h['number'],tuple(h['vertices'])) for key,h in v['layout']['hexes'].items()}
    g.phase='action';g.current_player=p;g.normal_turn_player=p;g.acting_players=[p];g.turn=v['turn'];g.setup_index=len(g.setup_order)
    g.target_score=v['scenario']['target_score']
    g.board.buildings={x:Building(b['owner'],BuildingKind[b['kind']]) for x,b in v['buildings'].items()}
    g.board.routes={x:Route(r['owner'],RouteKind[r['kind']]) for x,r in v['routes'].items()}
    g.board.robber_hex=v['robber_hex'];g.board.pirate_hex=v['pirate_hex']
    g.bank={r:v['bank'][r.name] for r in Resource}
    for i,player in enumerate(g.players):
        public=v['players'][i]
        player.played_knights=public['played_knights'];player.improvements=dict(public['improvements'])
        player.defender_points=public['defender_points'];player.progress_vp=public['progress_vp']
        player.island_points=public['public_score_breakdown']['New island bonus']
    own=g.players[p];own.resources={r:v['you']['resources'][r.name] for r in Resource}
    own.commodities={r:v['you']['commodities'][r.name] for r in Commodity}
    own.development=list(v['you']['development_cards']);own.new_development=list(v['you']['new_development_cards'])
    own.progress_cards=list(v['you']['progress_cards']);own.home_islands=set(v['you']['home_islands']);own.settled_islands=set(v['you']['settled_islands'])
    fleet=v['you'].get('merchant_fleet')
    own.merchant_fleet=next((r for r in (*Resource,*Commodity) if r.name==fleet),None)
    g.longest_route_owner=next((i for i,row in enumerate(v['players']) if row['has_longest_route']),None)
    g.largest_army_owner=next((i for i,row in enumerate(v['players']) if row['has_largest_army']),None)
    if ck:
        g.commodity_bank={r:v['commodity_bank'][r.name] for r in Commodity}
        g.board.knights={x:Knight(k['owner'],KnightLevel[k['level']],k['active']) for x,k in v['knights'].items()}
        g.walls=set(v['walls']);g.metropolis_tracks=dict(v['metropolis_tracks']);g.merchant=deepcopy(v['merchant'])
        g.barbarian_distance=v['barbarian']['distance'];g.barbarians_have_attacked=v['barbarian']['attacked']
    result=RustGame(g)
    expected={signature(a) for a in obs['action_templates'] if a['type'] in SAFE}
    actual={signature(a) for a in result._legal_actions(p) if a['type'] in SAFE}
    if expected!=actual:raise ValueError(f'public simulator action mismatch: {expected^actual}')
    return result


def value(obs):
    c=_Context(obs,DEFAULT_WEIGHTS);v=c.view;p=c.seat
    production=sum(c.production[x]*(1 if b['kind']=='SETTLEMENT' else 2) for x,b in c.own.items())
    improvements=sum(v['you']['improvements'].values())
    # Fixed public cutoff evaluator, not a learned win probability.
    return (10*v['players'][p]['score'] + production/5 + 1.5*improvements
            + 2*min(c.defense,c.cities) + .2*sum(c.hand.values())
            + .5*len(c.connected & c.sites))


class SearchPolicy(ExpansionBuilder):
    def __init__(self,seed,method='mcts',iterations=16,depth=3):
        super().__init__(seed);self.method=method;self.iterations=iterations;self.depth=depth
        self.searches=0;self.simulations=0

    def choose_action(self,obs):
        winning=immediate_win(obs)
        if winning is not None:return winning
        baseline=super().choose_action(obs)
        if obs['view']['phase']!='action' or baseline['type'] not in SAFE:return baseline
        root_game=public_simulator(obs);seat=obs['view']['you']['id']
        choices,_,_=menu(obs,safe=True,limit=2)
        # Same bounded roots for flat and UCT, always including Builder's choice.
        context=_Context(obs,DEFAULT_WEIGHTS)
        choices=sorted(choices,key=lambda a:(-context.score(a),signature(a)))[:7]
        for a in (baseline,{'type':'end_turn'}):
            if a not in choices:choices.append(a)
        if len(choices)<2:return baseline
        nodes={};start=value(obs)
        root_visits=[0]*len(choices);root_values=[0.]*len(choices)
        for iteration in range(self.iterations):
            game=clone(root_game);path=[];history=();stopped=False
            for depth in range(self.depth):
                view=obs if depth==0 else observe(game,seat)
                candidates=choices if depth==0 else menu(view,safe=True,limit=2)[0]
                if not candidates:break
                if history not in nodes:nodes[history]=([0]*len(candidates),[0.]*len(candidates))
                visits,values=nodes[history]
                if self.method=='flat' and depth==0:index=iteration%len(candidates)
                elif self.method=='flat':
                    c=_Context(view,DEFAULT_WEIGHTS);index=max(range(len(candidates)),key=lambda i:c.score(candidates[i]))
                else:
                    unseen=[i for i,n in enumerate(visits) if not n]
                    index=self.rng.choice(unseen) if unseen else max(range(len(candidates)),key=lambda i:
                        values[i]/visits[i]+math.sqrt(2*math.log(sum(visits))/visits[i]))
                path.append((visits,values,index));history+= (signature(candidates[index]),)
                if depth==0:root_index=index
                if candidates[index]['type']=='end_turn':stopped=True;break
                game.act(seat,candidates[index])
                if game.winner is not None:break
            reward=1. if game.winner==seat else math.tanh((value(observe(game,seat))-start)/10)
            for visits,values,index in path:visits[index]+=1;values[index]+=reward
            root_visits[root_index]+=1;root_values[root_index]+=reward
        self.searches+=1;self.simulations+=self.iterations
        index=max(range(len(choices)),key=lambda i:(root_values[i]/root_visits[i] if root_visits[i] else -math.inf,root_visits[i]))
        return deepcopy(choices[index])
