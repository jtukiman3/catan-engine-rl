"""Opt-in exact Builder objective without computing unused feature fields."""
from collections import Counter
from contextlib import contextmanager


def value(position):
    from catan_engine.features import COSTS,turns_to_afford
    from catan_engine.model import BuildingKind
    p=position.seat;vp=position.scores()[p]
    if vp>=position.target:return 10000.
    income=position.production()[p];total=sum(income.values());variety=sum(v>0 for v in income.values())
    rates=position.trade_rates(p);sites,_=position.expansion(p)
    buildings=[b for b in position.board.buildings.values() if b.owner==p]
    settlements=sum(b.kind is BuildingKind.SETTLEMENT for b in buildings);cities=len(buildings)-settlements
    if 'pips' not in position._cache:
        pips=Counter()
        for h in position.board.hexes.values():
            if h.number is not None:
                for v in h.vertices:pips[v]+=6-abs(7-h.number)
        position._cache['pips']=pips
    pips=position._cache['pips'];quality=sum(sorted((pips[v]/(d+1) for v,d in sites.items()),reverse=True)[:3])
    route=position.lengths()[p];knights=position.knights[p];cards=len(position.cards)+len(position.new_cards)
    hand=sum(position.hand.values());risk=int(hand//2)/6 if hand>7 else 0
    rounds={r:v*position.players for r,v in income.items()}
    city=turns_to_afford(position.hand,rounds,COSTS['city'],rates) if cities<4 and settlements else 0.
    settlement=turns_to_afford(position.hand,rounds,COSTS['settlement'],rates) if settlements<5 and sites else 0.
    return (20*vp+8*total+2*variety+.08*quality+.3*min(route,4)+.7*min(knights,3)+.6*cards+.1*hand-.25*risk-.25*city-.35*settlement)


@contextmanager
def enabled():
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    original=BuildPolicy.value;stats=dict(calls=0)
    def faster(self,p):
        if not isinstance(p,Position):return original(self,p)
        stats['calls']+=1;return value(p)
    BuildPolicy.value=faster
    try:yield stats
    finally:BuildPolicy.value=original
