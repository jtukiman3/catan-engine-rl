"""Research search primitives using observation-derived worlds and native copies."""
from copy import deepcopy
import json


def clone(game):
    from catan_engine.rust_backend import RustGame
    result=object.__new__(RustGame);result.native=game.native.duplicate();result._status=result.native.status()
    return result


def observe(game,seat,step,events):
    """Only fields consumed by the fixed research policies; public/own view."""
    view=game.agent_view(seat)
    actions=sorted(view.pop('legal_actions'),key=lambda a:json.dumps(a,sort_keys=True))
    if seat not in game.acting_players:actions=[]
    view['visible_events']=list(events)
    return dict(view=view,action_templates=actions,step=step)


def world(observation,seed):
    from catan_engine.lookahead import sample_game
    from catan_engine.rust_backend import RustGame
    return RustGame(sample_game(observation,seed))


def rollout(game,seat,seed,*,mode='builder',horizon=None,max_steps=2000,events=(),initial_turn=None):
    from catan_engine.graph_experiment import apply
    from catan_engine.tactical import BuildPolicy
    from catan_engine.rl import RandomPolicy
    if len(game.native.scores(False))!=3:raise ValueError('rollout supports Base3 only')
    agents=[BuildPolicy(seed+i) if mode=='builder' else RandomPolicy(seed+i,favor_building=True) for i in range(3)]
    events=deepcopy(list(events));start=game.turn if initial_turn is None else initial_turn
    event_offset=max((e['step'] for e in events),default=0)
    for step in range(max_steps):
        if game.winner is not None:return dict(completed=True,terminal=True,winner=game.winner,steps=step,turns=game.turn-start)
        if horizon is not None and game.turn>=start+3*horizon and game.current_player==seat and game.phase=='action':
            return dict(completed=True,terminal=False,winner=None,steps=step,turns=game.turn-start)
        actor=game.acting_players[0]
        # The forced roll requires neither a full JSON view nor policy scoring.
        actions=json.loads(game.native.legal_actions(actor))
        if actions==[dict(type='roll')]:action=actions[0]
        else:action=agents[actor].choose_action(observe(game,actor,event_offset+step+1,events))
        apply(game,actor,action)
        if action['type']=='play_development':events.append(dict(step=event_offset+step+1,player=actor,action=deepcopy(action)))
    return dict(completed=game.winner is not None,terminal=game.winner is not None,winner=game.winner,steps=max_steps,turns=game.turn-start)
