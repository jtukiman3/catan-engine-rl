"""Observation-only (1+1) rolling-horizon evolution, research prototype.

Genes are quantiles into the SAME legal macro menu used by information_search.
Future menus are rebuilt from simulated own observations, so a gene cannot issue
an illegal fixed future action. Execute the first macro, then evolve anew.
Fitness is a heuristic cutoff, not a win probability; opponents are Builder.
"""
from copy import deepcopy
import json
import random
import time

import information_search as shared
import search_rollout as engine


def evaluate(observation, game, genome, seed, *, horizon=2, max_steps=240):
    from catan_engine.features import Position
    from catan_engine.graph_experiment import apply
    from catan_engine.tactical import BuildPolicy
    p = Position.from_observation(observation)
    agents = [BuildPolicy(seed + q + 1) for q in range(3)]
    events = deepcopy(observation['view'].get('visible_events', []))
    offset = max((e['step'] for e in events), default=0)
    plan, depth = [], 0
    for step in range(max_steps):
        if game.winner is not None or (game.turn >= p.turn + 3*horizon
                and game.current_player == p.seat and game.phase == 'action'):
            return shared.utility(game, p.seat, events, offset+step+1), step, depth, game.winner is not None
        seat = game.acting_players[0]
        if plan:
            if seat != p.seat:
                raise ValueError('macro interrupted')
            action = plan.pop(0)
        elif seat == p.seat and game.phase == 'action' and depth < len(genome):
            obs = observation if depth == 0 else engine.observe(game, seat, offset+step+1, events)
            choices = shared.candidates(obs)
            index = next((i for i,c in enumerate(choices) if c['winning']), None)
            if index is None:
                index = min(int(genome[depth]*len(choices)), len(choices)-1)
            plan = deepcopy(choices[index]['actions'])
            action = plan.pop(0)
            depth += 1
        else:
            actions = json.loads(game.native.legal_actions(seat))
            action = actions[0] if actions == [dict(type='roll')] else agents[seat].choose_action(engine.observe(game,seat,offset+step+1,events))
        apply(game,seat,action)
        if action['type'] == 'play_development':
            events.append(dict(step=offset+step+1,player=seat,action=deepcopy(action)))
    if game.winner is not None:
        return shared.utility(game,p.seat,events,offset+max_steps+1),max_steps,depth,True
    return None,max_steps,depth,False


def search(observation, seed, *, iterations=24, seconds=None, horizon=2, max_steps=240, length=4,active_mutation=False):
    from catan_engine.features import Position
    if min(iterations,horizon,max_steps,length) < 1 or seconds is not None and seconds <= 0:
        raise ValueError('positive budgets required')
    started = time.perf_counter()
    choices = shared.candidates(observation)
    p = Position.from_observation(observation)
    if p.players != 3 or p.phase != 'action' or p.current_player != p.seat:
        raise ValueError('Base3 own-action search only')
    forced = next((i for i,c in enumerate(choices) if c['winning']),None)
    baseline = max(range(len(choices)),key=lambda i:shared._candidate_value(choices[i],p.target))
    if forced is not None or len(choices) == 1:
        index = forced if forced is not None else 0
        return deepcopy(choices[index]['actions']),dict(method='rhea',simulations=0,forced=forced is not None,seconds=time.perf_counter()-started,candidates=len(choices))
    rng = random.Random(seed)
    # An unevaluated/unfinished comparison retains the public heuristic fallback.
    incumbent = [(baseline+.5)/len(choices)] + [rng.random() for _ in range(length-1)]
    simulations = completed = caps = generations = accepted = steps = terminal = max_depth = 0
    active_length = min(length, horizon)
    def available():
        return simulations < iterations and (seconds is None or time.perf_counter()-started < seconds)
    while simulations + 4 <= iterations and available():
        challenger = incumbent.copy()
        if active_mutation:
            locus = 0 if rng.random() < .5 else rng.randrange(active_length)
            if locus == 0:
                old = min(int(incumbent[0]*len(choices)),len(choices)-1)
                other = rng.choice([i for i in range(len(choices)) if i != old])
                challenger[0] = (other+.5)/len(choices)
            else:
                challenger[locus] = rng.random()
        else:
            locus = rng.randrange(length)
            challenger[locus] = rng.random()
            for j in range(length):
                if j != locus and rng.random() < 1/length:
                    challenger[j] = rng.random()
        generation_depth = 1
        fitness = [[], []]
        for draw in range(2):
            if not available():
                break
            world_seed = seed + 1009*(generations*2+draw)
            sampled = engine.world(observation,world_seed)
            # Both genomes see identical reconstructed world/chance streams.
            for k,genome in enumerate((incumbent,challenger)):
                if not available():
                    break
                value,n,depth,is_terminal = evaluate(observation,engine.clone(sampled),genome,world_seed,horizon=horizon,max_steps=max_steps)
                simulations += 1
                completed += value is not None
                caps += value is None
                steps += n
                terminal += is_terminal
                max_depth = max(max_depth,depth)
                generation_depth = max(generation_depth,depth)
                if value is not None:
                    fitness[k].append(value)
        if all(len(f) == 2 for f in fitness) and sum(fitness[1]) > sum(fitness[0]):
            incumbent = challenger
            accepted += 1
        active_length = min(length,generation_depth)
        generations += 1
    selected = min(int(incumbent[0]*len(choices)),len(choices)-1)
    return deepcopy(choices[selected]['actions']),dict(method='rhea',simulations=simulations,completed=completed,caps=caps,generations=generations,accepted=accepted,terminal=terminal,seconds=time.perf_counter()-started,candidates=len(choices),selected=selected,steps=steps,max_tree_depth=max_depth,active_length=active_length)

