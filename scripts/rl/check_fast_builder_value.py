#!/usr/bin/env python3
"""Exact original-vs-specialized scalar scores on real games and legal afterstates."""
import gzip
import json
from pathlib import Path
from experiment_online_rl import configure,write
import fast_builder_value

ROOT=Path(__file__).resolve().parents[2]


def main():
    root=ROOT/'work/information-search-main-20261004';configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.features import Position
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.tactical import BuildPolicy
    old=BuildPolicy(0);checks=0;games=0
    for row in json.loads((root/'smoke.json').read_text()):
        payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));game=from_state(payload['initial_state']);events=[]
        for step,(seat,action) in enumerate(payload['trace']):
            if not game.phase.startswith('setup_'):
                obs=observe(game,seat,step);obs['view']['visible_events']=list(events);p=Position.from_observation(obs)
                assert old.value(p)==fast_builder_value.value(p);checks+=1
                if game.phase=='action':
                    for a in obs['action_templates']:
                        if a['type'] in ('build_route','build_city','build_settlement','maritime_trade') or a.get('card') in ('KNIGHT','YEAR_OF_PLENTY'):
                            after=p.after(a);assert old.value(after)==fast_builder_value.value(after);checks+=1
            apply(game,seat,action)
            if action['type']=='play_development':events.append(dict(step=step+1,player=seat,action=action))
        games+=1
    write(ROOT/'work/fast-builder-value-20261004/scalar-audit.json',dict(games=games,exact_scalar_comparisons=checks));print(games,checks,flush=True)


if __name__=='__main__':main()
