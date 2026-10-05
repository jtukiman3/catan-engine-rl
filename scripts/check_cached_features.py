from pathlib import Path
from experiment_online_rl import configure


def modules():
    root=Path(__file__).parents[1]
    configure(root/'work/information-search-main-20261004/source')
    import cached_features
    from catan_engine.features import Position
    from catan_engine.graph_experiment import initial,observe,placement,apply
    game,_=initial(61001,3)
    while game.phase.startswith('setup_'):
        seat=game.acting_players[0];obs=observe(game,seat,1);apply(game,seat,placement(obs,61001))
    return cached_features,Position,Position.from_observation(observe(game,game.current_player,1))


def test_cached_features_copy_and_mutable_state_keys(modules):
    cache,Position,p=modules;original=Position.feature_values
    baseline=original(p)
    with cache.enabled() as stats:
        result=p.feature_values();assert result==baseline
        result['vp']=-123
        assert p.feature_values()==baseline and stats['hits']==1
        after=p.clone();after.hand['ORE']+=3
        assert after.feature_values()==original(after)
        assert after.feature_values()!=baseline
        # A clone shares the cache, but changing ownership, cards, counts or
        # rules metadata must not reuse another position's full feature row.
        for field,value in [('target',11),('current_player',(p.current_player+1)%3),
                            ('cards',['VICTORY_POINT']),('new_cards',['KNIGHT']),
                            ('knights',[2,1,0]),('hand_counts',[9,4,3]),
                            ('development_left_upper',0)]:
            after=p.clone();setattr(after,field,value)
            assert after.feature_values()==original(after)
        assert p.feature_values()==baseline
    assert Position.feature_values is original


def test_context_restores_original_after_failure(modules):
    cache,Position,p=modules;original=Position.feature_values
    try:
        with cache.enabled():
            assert p.feature_values()==original(p)
            raise RuntimeError('intentional exit')
    except RuntimeError:pass
    assert Position.feature_values is original


if __name__=="__main__":
    data=modules();test_cached_features_copy_and_mutable_state_keys(data);test_context_restores_original_after_failure(data);print("Feature-cache mutation, copy and exception-restoration checks passed.")
