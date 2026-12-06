"""Progress-card choice and timing scores for the expansion Builder.

Public information only: the board, buildings, knights, every seat's public
hand count, and the Builder's own hand and purchase targets. Scores are in the
Builder's units; ``weights['card']`` (2.5) is the flat value every play had
before 2026-10-15, when the choice among a card's templates was random.
"""

RESOURCE_TERRAIN = dict(hills='BRICK', forest='LUMBER', pasture='WOOL', fields='GRAIN', mountains='ORE')
COMMODITY_TERRAIN = dict(forest='PAPER', pasture='CLOTH', mountains='COIN')
LEVELS = dict(BASIC=1, STRONG=2, MIGHTY=3)
CARD_POLICIES = ('flat', 'scored', 'timed', 'smart')
MONOPOLY_POLICIES = ('legacy', 'holdings', 'expected')
SURPLUS_CARD = 0.25  # a taken card no purchase target needs: about a quarter card at a 4:1 bank rate
MAX_HELD = 4  # the engine forces a discard above four progress cards
# Benefit per play in docs/benchmarks/ck-card-value-2026-10-15.md, best first; the Spy picks by it.
CARD_RANK = ('ROAD_BUILDING', 'IRRIGATION', 'WEDDING', 'MINING', 'RESOURCE_MONOPOLY', 'SMITH', 'ENGINEER',
             'MEDICINE', 'MASTER_MERCHANT', 'MERCHANT', 'WARLORD', 'BISHOP', 'SPY', 'CRANE', 'TRADE_MONOPOLY',
             'MERCHANT_FLEET', 'DIPLOMAT', 'ALCHEMIST', 'INVENTOR', 'DESERTER', 'SABOTEUR', 'COMMERCIAL_HARBOR',
             'INTRIGUE')


def pips(number):
    return 0 if number in (None, 7) else 6 - abs(7 - number)


def rivals(context):
    return [p['id'] for p in context.view['players'] if p['id'] != context.seat]


def rival_mean(values, context):
    others = [values[i] for i in rivals(context)]
    return sum(others) / len(others) if others else 0.0


def cards_per_roll(building, terrain):
    """Cards one building yields per hit of its hex: a city yields two (one is a commodity on forest, pasture, mountains)."""
    if terrain not in RESOURCE_TERRAIN and terrain != 'gold':
        return 0
    return 2 if building['kind'] in ('CITY', 'METROPOLIS') else 1


def yield_by_total(context):
    """Per dice total, the cards each seat would receive; the robber's hex yields nothing."""
    v = context.view
    table = {total: [0] * len(v['players']) for total in range(2, 13)}
    for hid, h in context.hexes.items():
        if not h.get('number') or hid == v.get('robber_hex'):
            continue
        for x in h['vertices']:
            b = context.buildings.get(x)
            if b:
                table[h['number']][b['owner']] += cards_per_roll(b, h['terrain'])
    return table


def pip_delta(context, hex_a, hex_b):
    """Per seat, the change in building-weighted pips if the two number tokens were swapped."""
    a, b = context.hexes[hex_a], context.hexes[hex_b]
    delta = [0] * len(context.view['players'])
    for h, new_number in ((a, b.get('number')), (b, a.get('number'))):
        change = pips(new_number) - pips(h.get('number'))
        for x in h['vertices']:
            bld = context.buildings.get(x)
            if bld:
                delta[bld['owner']] += change * cards_per_roll(bld, h['terrain'])
    return delta


def need(context, material):
    """Largest shortfall of this material across the Builder's purchase targets."""
    return max((max(0, cost.get(material, 0) - context.hand.get(material, 0))
                for _, cost, _ in context.targets), default=0)


def surplus(context, material):
    """Cards of this material beyond what the most demanding purchase target needs."""
    reserved = max((cost.get(material, 0) for _, cost, _ in context.targets), default=0)
    return max(0, context.hand.get(material, 0) - reserved)


def rival_production(context, material):
    """Pips of this material on hexes rivals build on: resources from any building, commodities from cities only."""
    total = 0
    for h in context.hexes.values():
        resource, commodity = RESOURCE_TERRAIN.get(h['terrain']), COMMODITY_TERRAIN.get(h['terrain'])
        if material not in (resource, commodity):
            continue
        for x in h['vertices']:
            b = context.buildings.get(x)
            if b and b['owner'] != context.seat and (material == resource or b['kind'] in ('CITY', 'METROPOLIS')):
                total += pips(h.get('number'))
    return total


def robber_block(context, hex_id):
    """The block part of robber_hex_score: the hex's pips times the cards it stops (each rival building +1 per
    card, own -2 per card) over 5. A blocked 6 on one rival settlement is 1.0; no hex (None) is 0."""
    if hex_id is None:
        return 0.0
    h = context.hexes[hex_id]
    blocked = 0
    for x in h['vertices']:
        b = context.buildings.get(x)
        if b:
            blocked += (-2 if b['owner'] == context.seat else 1) * cards_per_roll(b, h['terrain'])
    return pips(h.get('number')) * blocked / 5


def robber_hex_score(context, hex_id):
    """Robber value of one hex: robber_block plus 0.3 per rival on it with cards to steal. The Bishop and
    token_policy 'bishop'/'pirate' use it."""
    victims = set()
    for x in context.hexes[hex_id]['vertices']:
        b = context.buildings.get(x)
        if b and b['owner'] != context.seat and context.view['players'][b['owner']]['public_hand_count'] > 0:
            victims.add(b['owner'])
    return robber_block(context, hex_id) + 0.3 * len(victims)


def monopoly_take(context, action, expected=False):
    """Cards a Resource (up to 2 per rival) or Trade (up to 1 per rival) Monopoly takes, from public information.

    The rivals' total of the material is exact (supply - bank - own hand), but not how it is split between them.
    Default ('holdings', the evaluated rule): min(total, sum of per-rival caps, each also capped by that rival's
    public hand count). This is an UPPER BOUND: six ORE all in one hand yield 2, not 6.
    ``expected=True`` ('expected'): each held copy is in rival i's hand with probability proportional to i's
    public hand count, so rival i's copies are Binomial(total, p_i); the take is the sum of
    E[min(cap, copies, hand count)] (Codex review 2026-12-02)."""
    v = context.view
    if action['card'] == 'RESOURCE_MONOPOLY':
        material, cap = action['resource'], 2
        held = v['supply']['resources'] - v['bank'][material] - v['you']['resources'][material]
    else:
        material, cap = action['commodity'], 1
        held = v['supply']['commodities'] - v['commodity_bank'][material] - v['you']['commodities'][material]
    hands = {i: v['players'][i]['public_hand_count'] for i in rivals(context)}
    held = max(0, held)
    if not expected:
        return min(held, sum(min(cap, n) for n in hands.values()))
    total_hand = sum(hands.values())
    if not held or not total_hand:
        return 0.0
    take = 0.0
    for n in hands.values():
        p = n / total_hand
        q0 = (1 - p) ** held  # P(no copy)
        q1 = held * p * (1 - p) ** (held - 1)  # P(exactly one copy)
        limit = min(cap, n)
        take += (1 - q0) * (limit >= 1) + (1 - q0 - q1) * (limit >= 2)  # E[min(limit, X)] = sum P(X >= k)
    return take


def monopoly_bonus(context, action):
    """monopoly_policy 'holdings': taken cards a purchase target is short of count 1 each, the rest SURPLUS_CARD."""
    material = action['resource'] if action['card'] == 'RESOURCE_MONOPOLY' else action['commodity']
    take = monopoly_take(context, action, expected=context.monopoly_policy == 'expected')
    short = need(context, material)
    return min(take, short) + SURPLUS_CARD * max(0, take - short)


def leader_multiplier(context, seat_id):
    """Weight >= 1.0 emphasizing rivals close to victory."""
    v = context.view
    target = v['scenario']['target_score']
    vp = v['players'][seat_id].get('visible_score', v['players'][seat_id]['score'])
    gap = max(0, target - vp)
    if gap <= 1:
        return 2.6
    if gap == 2:
        return 2.0
    if gap == 3:
        return 1.45
    return 1.0


def _alchemist_prog_ev(view, seat_id, red_die):
    """Expected progress cards drawn by ``seat_id`` when ``red_die`` (1..6) is rolled on non-7."""
    imps = view['players'][seat_id]['improvements']
    # Event die has 3 progress faces out of 6 (SCIENCE, TRADE, POLITICS -> 1/6 each).
    return sum((1.0 / 6.0) for track in ('SCIENCE', 'TRADE', 'POLITICS')
               if imps.get(track, 0) >= 1 and red_die <= imps[track] + 1)


def smart_card_score(context, action):
    """Timing- and red-die-aware C&K progress-card scorer (card_policy='smart')."""
    v = context.view
    card = action['card']
    held_cnt = len(v['you']['progress_cards'])
    must_spend = held_cnt >= MAX_HELD

    if card in ('RESOURCE_MONOPOLY', 'TRADE_MONOPOLY'):
        take = monopoly_take(context, action, expected=(context.monopoly_policy == 'expected'))
        if take <= 0 and not must_spend:
            return -1.0
        material = action['resource'] if card == 'RESOURCE_MONOPOLY' else action['commodity']
        short = need(context, material)
        # Hold monopoly if it only grabs 1 non-needed card early and hand isn't full
        if short == 0 and take < 2.0 and not must_spend:
            return -0.5
        return context.w['card'] + min(take, short) * 1.35 + SURPLUS_CARD * max(0.0, take - short)

    if card == 'MEDICINE':
        # Saves 1 ORE + 1 GRAIN (~2.5 units) so raw build_city never outscores Medicine via hand_risk!
        return context._score({'type': 'build_city', 'vertex': action['vertex']}) + 2.5

    if card == 'CRANE':
        improve = {key: value for key, value in action.items() if key != 'card'}
        return context._score({**improve, 'type': 'improve_city'}) + 1.5

    if card == 'ALCHEMIST':
        red, yellow = action['dice'][0], action['dice'][1]
        total = red + yellow
        if total == 7:
            hand_sz = sum(context.hand.values())
            if hand_sz > context.hand_limit():
                return -2.0  # never self-discard with Alchemist!
            robber_verts = context.hexes.get(v.get('robber_hex'), {}).get('vertices', ())
            own_robbed = any(x in context.own for x in robber_verts)
            rich_rivals = sum(
                (p['public_hand_count'] // 2) * leader_multiplier(context, p['id'])
                for p in v['players']
                if p['id'] != context.seat and p['public_hand_count'] > 7 + 2 * p.get('walls', 0)
            )
            net_7 = (1.8 if own_robbed else 0.0) + 0.45 * rich_rivals
            if net_7 < 1.5 and not must_spend:
                return -1.0
            return context.w['card'] + net_7 - 0.5
        yields = yield_by_total(context)[total]
        own_y = yields[context.seat]
        opp_ids = rivals(context)
        opp_y = (sum(yields[i] * leader_multiplier(context, i) for i in opp_ids) / len(opp_ids)) if opp_ids else 0.0
        own_p = _alchemist_prog_ev(v, context.seat, red)
        opp_p = (sum(_alchemist_prog_ev(v, i, red) * leader_multiplier(context, i) for i in opp_ids) / len(opp_ids)) if opp_ids else 0.0
        # Progress cards are worth ~1.8 resource cards
        net = (own_y - 0.55 * opp_y) + 1.8 * (own_p - 0.75 * opp_p)
        if net < 1.15 and not must_spend:
            return -1.0
        return context.w['card'] + net

    if card == 'INVENTOR':
        delta = pip_delta(context, action['hex_a'], action['hex_b'])
        opp_ids = rivals(context)
        opp_d = (sum(delta[i] * leader_multiplier(context, i) for i in opp_ids) / len(opp_ids)) if opp_ids else 0.0
        net = delta[context.seat] - 0.75 * opp_d
        if net <= 0.25 and not must_spend:
            return -1.0  # never swap down own production!
        return context.w['card'] + 0.65 * net

    if card == 'MERCHANT_FLEET':
        material = action['material']
        if context.rates.get(material, 4) <= 2:
            return -1.0 if not must_spend else 0.05
        surp = surplus(context, material)
        if surp < 2 and not must_spend:
            return -1.0  # hold Merchant Fleet until we actually hold >=2 surplus to convert at 2:1!
        return context.w['card'] + 0.8 * min(4, surp // 2)

    if card == 'WEDDING':
        my_vp = v['players'][context.seat].get('visible_score', v['players'][context.seat]['score'])
        richer = [p for p in v['players']
                  if p['id'] != context.seat and p.get('visible_score', p['score']) > my_vp]
        expected_take = sum(min(2, p['public_hand_count']) for p in richer)
        if expected_take == 0 and not must_spend:
            return -1.0
        return context.w['card'] + 0.85 * expected_take

    if card == 'MASTER_MERCHANT':
        target = v['players'][action['player']]
        if target['public_hand_count'] == 0 and not must_spend:
            return -1.0
        return context.w['card'] + 0.7 * min(2, target['public_hand_count']) + 0.2 * leader_multiplier(context, action['player'])

    if card == 'COMMERCIAL_HARBOR':
        com_supply = v.get('supply', {}).get('commodities', 12)
        opp_com_total = sum(
            max(0, com_supply - v['commodity_bank'][c] - v['you']['commodities'][c])
            for c in ('CLOTH', 'PAPER', 'COIN')
        )
        own_surplus_res = sum(surplus(context, r) for r in ('BRICK', 'LUMBER', 'WOOL', 'GRAIN', 'ORE'))
        if (opp_com_total <= 0 or own_surplus_res <= 0) and not must_spend:
            return -1.0
        return context.w['card'] + 0.5 * min(own_surplus_res, opp_com_total)

    if card == 'SABOTEUR':
        my_vp = v['players'][context.seat].get('visible_score', v['players'][context.seat]['score'])
        dropped = sum(
            (p['public_hand_count'] // 2) * leader_multiplier(context, p['id'])
            for p in v['players']
            if p['id'] != context.seat and p.get('visible_score', p['score']) >= my_vp
        )
        if dropped < 1.5 and not must_spend:
            return -0.5
        return context.w['card'] + 0.4 * dropped

    if card == 'BISHOP':
        h_id = action['hex']
        victims = {
            b['owner'] for x in context.hexes[h_id]['vertices']
            if (b := context.buildings.get(x)) and b['owner'] != context.seat
            and v['players'][b['owner']]['public_hand_count'] > 0
        }
        block = sum(
            (-2.2 if b['owner'] == context.seat else leader_multiplier(context, b['owner']))
            * cards_per_roll(b, context.hexes[h_id]['terrain'])
            for x in context.hexes[h_id]['vertices']
            if (b := context.buildings.get(x))
        ) * pips(context.hexes[h_id].get('number')) / 5.0
        return context.w['card'] + block + 0.65 * len(victims)

    if card in ('SPY', 'DESERTER'):
        pid = action['player']
        target = v['players'][pid]
        lm = leader_multiplier(context, pid)
        if card == 'SPY':
            if target['progress_count'] == 0 and not must_spend:
                return -1.0
            return context.w['card'] + (0.45 * target['progress_count'] + 0.1 * target['score']) * lm
        str_sum = sum(LEVELS[k['level']] for k in v.get('knights', {}).values() if k['owner'] == pid)
        return context.w['card'] + 0.45 * str_sum * lm

    if card == 'IRRIGATION':
        cnt = sum(
            1 for h in context.hexes.values()
            if h['terrain'] == 'fields' and any(x in context.own for x in h['vertices'])
        )
        if cnt == 0 and not must_spend:
            return -1.0
        return context.w['card'] + 1.1 * cnt

    if card == 'MINING':
        cnt = sum(
            1 for h in context.hexes.values()
            if h['terrain'] == 'mountains' and any(x in context.own for x in h['vertices'])
        )
        if cnt == 0 and not must_spend:
            return -1.0
        return context.w['card'] + 1.25 * cnt

    return context.w['card'] + choice_bonus(context, action)


def card_score(context, action):
    """Full Builder score of one ``play_progress`` template."""
    if context.card_policy == 'smart':
        return smart_card_score(context, action)
    card = action['card']
    if card in ('RESOURCE_MONOPOLY', 'TRADE_MONOPOLY') and context.monopoly_policy != 'legacy':
        # Nothing to take: keep the card for later (unless holding it would force a progress-card discard).
        if monopoly_take(context, action) == 0 and len(context.view['you']['progress_cards']) < MAX_HELD:
            return -1.0
        return context.w['card'] + monopoly_bonus(context, action)
    if card == 'CRANE':  # a discounted improvement: worth what the improvement is worth, plus the saving
        improve = {key: value for key, value in action.items() if key != 'card'}
        return context._score({**improve, 'type': 'improve_city'}) + 0.5  # no hand_risk credit: the cost differs
    if card == 'MEDICINE':  # a discounted city
        return context._score({'type': 'build_city', 'vertex': action['vertex']}) + 0.5
    return context.w['card'] + choice_bonus(context, action)


def choice_bonus(context, action):
    """Bonus over the flat card weight that orders the templates of one card."""
    card = action['card']
    if card == 'ALCHEMIST':
        total = action['dice'][0] + action['dice'][1]
        if total == 7:
            return -1.0
        yields = yield_by_total(context)[total]
        return yields[context.seat] - 0.5 * rival_mean(yields, context)
    if card == 'INVENTOR':
        delta = pip_delta(context, action['hex_a'], action['hex_b'])
        return 0.5 * (delta[context.seat] - rival_mean(delta, context))
    if card == 'MERCHANT_FLEET':
        material = action['material']
        if context.rates.get(material, 4) <= 2:
            return 0.0
        return 0.5 * min(3, surplus(context, material) // 2)
    if card == 'RESOURCE_MONOPOLY':
        return need(context, action['resource']) + rival_production(context, action['resource']) / 10
    if card == 'TRADE_MONOPOLY':
        return need(context, action['commodity']) + rival_production(context, action['commodity']) / 5
    if card == 'MERCHANT':
        resource = RESOURCE_TERRAIN.get(context.hexes[action['hex']]['terrain'])
        if resource is None or context.rates.get(resource, 4) <= 2:
            return 0.0
        return 0.25 * context.hand.get(resource, 0)
    if card == 'BISHOP':
        return robber_hex_score(context, action['hex'])
    if card in ('SPY', 'MASTER_MERCHANT', 'DESERTER'):
        target = context.view['players'][action['player']]
        if card == 'SPY':
            return 0.3 * target['progress_count'] + 0.05 * target['score']
        if card == 'MASTER_MERCHANT':
            return 0.1 * target['public_hand_count']
        return 0.2 * sum(LEVELS[k['level']] for k in context.view.get('knights', {}).values()
                         if k['owner'] == action['player'])
    if card == 'DIPLOMAT':
        route = context.view['routes'][action['edge']]
        if route['owner'] == context.seat:
            return -0.5
        return 0.5 if context.view['players'][route['owner']]['has_longest_route'] else 0.2
    if card == 'SMITH':
        return 0.5 * len(action['vertices'])
    return 0.0


def followup_score(context, action):
    """Score of a ``progress_choice`` template (Spy pick, Deserter placement or removal, Commercial Harbor return)."""
    if 'count' in action:  # Wedding, Saboteur and Master Merchant counts are filled in by the Builder itself
        return 0.1
    if 'card' in action:  # Spy: take the card with the best measured benefit per play
        return 1.0 - CARD_RANK.index(action['card']) / len(CARD_RANK) if action['card'] in CARD_RANK else 0.0
    if 'commodity' in action:  # Commercial Harbor return: give the commodity held in largest number
        return 0.1 * context.hand.get(action['commodity'], 0) if action['commodity'] else 0.0
    if 'vertex' in action:
        if action['vertex'] is None:  # declining a Deserter knight is never right
            return -1.0
        if 'level' in action:  # Deserter placement: beside an own city defends it
            near_city = any(context.own.get(n, {}).get('kind') in ('CITY', 'METROPOLIS') for n, _ in context.adj[action['vertex']])
            return 0.5 + 0.5 * near_city
        knight = context.view.get('knights', {}).get(action['vertex'], {})  # losing a knight to a rival's Deserter
        return -0.3 * LEVELS.get(knight.get('level'), 0) - (0.5 if knight.get('active') else 0.0)
    return 0.1


def best_route(context):
    """Best value of a route Road Building could legally place next to the Builder's network.

    A route joins at an own building with any kind its edge allows, or at an unblocked vertex through an
    own route of the same kind; a rival building or knight on the vertex blocks the join.
    """
    routes = context.view['routes']
    values = []
    for x in context.connected - context.blocked_vertices:
        if x in context.own:
            kinds = {'ROAD', 'SHIP'}
        else:
            kinds = {routes[eid]['kind'] for _, eid in context.adj[x]
                     if eid in routes and routes[eid]['owner'] == context.seat}
        values += [context.route_value(eid, kind) for _, eid in context.adj[x] if eid not in routes
                   for kind in kinds & context.route_kinds[eid]]
    return max(values, default=-0.5)


def held(context, action):
    """Timing: True when this template should wait for a better moment (``timed`` policy only).

    Never holds at the hand limit: a fifth card would force a discard.
    """
    v = context.view
    if len(v['you']['progress_cards']) >= MAX_HELD:
        return False
    card = action['card']
    if card == 'WARLORD':
        inactive = sum(not k['active'] for k in context.knights)
        close = v.get('barbarian', {}).get('distance', 7) <= 2
        return inactive < 2 and not (inactive and close)
    if card == 'RESOURCE_MONOPOLY':
        others = rivals(context)
        hands = sum(v['players'][i]['public_hand_count'] for i in others)
        if hands < len(others):  # nobody has anything to take
            return True
        return hands < 3 * len(others) and not need(context, action['resource'])
    if card == 'MERCHANT_FLEET':
        return choice_bonus(context, action) <= 0
    if card == 'ALCHEMIST':
        total = action['dice'][0] + action['dice'][1]
        return total == 7 or yield_by_total(context)[total][context.seat] < 2
    if card == 'ROAD_BUILDING':
        return best_route(context) <= 0
    return False
