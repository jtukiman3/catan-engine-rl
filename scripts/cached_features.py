"""Opt-in exact feature memoization within one public Position cache lifetime.

Research-only context manager. Does not modify the engine source or frozen runs.
"""
from contextlib import contextmanager


def key(p):
    # Geometry/layout are immutable within the cache shared by Position.clone.
    # Include every mutable Position field plus board occupancy and robber.
    return ('complete_features_v1',p._buildings_key(),p._routes_key(),p.board.robber_hex,
            p.seat,p.players,p.target,tuple(p.hand.items()),tuple(p.bank.items()),
            tuple(p.cards),tuple(p.new_cards),tuple(p.knights),tuple(p.hand_counts),
            tuple(p.development_counts),p.development_left_upper,p.route_owner,p.army_owner,
            p.phase,p.current_player,p.turn)


@contextmanager
def enabled():
    from catan_engine.features import Position
    original=Position.feature_values;stats=dict(calls=0,hits=0,misses=0)
    def memoized(p):
        stats['calls']+=1;k=key(p)
        if k in p._cache:stats['hits']+=1;return dict(p._cache[k])
        stats['misses']+=1;result=original(p);p._cache[k]=dict(result);return result
    Position.feature_values=memoized
    try:yield stats
    finally:Position.feature_values=original
