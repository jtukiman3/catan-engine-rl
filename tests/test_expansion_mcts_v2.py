"""v2 public own-turn search: paired fidelity, macros, global evaluation, full games."""
from copy import deepcopy
from pathlib import Path
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / "rl"))

import pytest
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.model import Knight, Resource
from catan_engine.rust_backend import RustGame
from catan_engine.seafarers import SeafarersGame
from expansion_mcts_v2 import (SAFE, SearchPolicy, UnsupportedPosition, barbarian_term, check_scope, clone,
                               observe, public_projection, public_simulator, public_value, route_race_term,
                               signature, state_digest, trade_plan, urgency, value_terms)

CONFIGS = [('base', True), ('new-shores', False), ('new-shores', True)]


def _sample(actions):
    builds = [a for a in actions if a['type'] != 'maritime_trade']
    trades = [a for a in actions if a['type'] == 'maritime_trade']
    return sorted(builds, key=signature)[:2] + sorted(trades, key=signature)[:2]


def _safe(obs):
    return [a for a in obs['action_templates'] if a['type'] in SAFE and a['type'] != 'end_turn']


@pytest.mark.parametrize('scenario,ck', CONFIGS)
@pytest.mark.parametrize('players', [3, 4, 5, 6])
def test_own_turn_public_successors_match_engine(scenario, ck, players):
    game = RustGame(SeafarersGame(scenario, players, seed=4242, cities_knights=ck, domestic_trade=False))
    bots = [ExpansionBuilder(i) for i in range(players)]
    checked = special = 0
    for _ in range(3000):
        if game.winner is not None or checked >= 40 and (players < 5 or special >= 8):
            break
        seat = min(game.acting_players); obs = observe(game, seat)
        if game.phase == 'action':
            frozen = deepcopy(obs)
            simulated = public_simulator(obs)
            assert obs == frozen
            paired = obs['view']['paired_turn']
            assert (paired is not None) == (players >= 5)
            assert public_projection(observe(simulated, seat)) == public_projection(obs)
            for action in _sample(_safe(obs)):
                real, public = clone(game), clone(simulated)
                for _ in range(2):  # The action, then one SAFE follow-up from the successor.
                    real.act(seat, action); public.act(seat, action)
                    after = observe(real, seat)
                    assert public_projection(observe(public, seat)) == public_projection(after)
                    checked += 1; special += bool(paired and paired['is_special'])
                    follow = _sample(_safe(after)) if real.winner is None else []
                    if not follow:
                        break
                    action = follow[0]
        game.act(seat, bots[seat].choose_action(obs))
    assert checked >= 20
    if players >= 5:
        assert special >= 4


def test_unsupported_positions_raise_explicitly():
    classic = RustGame(SeafarersGame('base', 5, seed=3, turn_rule='classic', domestic_trade=False))
    islands = RustGame(SeafarersGame('four-islands', 4, seed=3, domestic_trade=False))
    for game in (classic, islands):
        obs = observe(game, game.current_player)
        with pytest.raises(UnsupportedPosition):
            check_scope(obs)
        with pytest.raises(UnsupportedPosition):
            SearchPolicy(1).choose_action(obs)
    setup = observe(RustGame(SeafarersGame('base', 4, seed=3, domestic_trade=False)), 0)
    with pytest.raises(UnsupportedPosition):
        public_simulator(setup)
    assert SearchPolicy(1).choose_action(setup)['type'] == 'setup_settlement'


def _action_position(scenario='base', players=4, seed=11, ck=True):
    """Python setup, then a hand-edited own action phase handed to the native engine."""
    game = SeafarersGame(scenario, players, seed=seed, cities_knights=ck, domestic_trade=False)
    bots = [ExpansionBuilder(i) for i in range(players)]
    while game.phase.startswith('setup'):
        seat = game.current_player
        view = game.view(seat)
        game.act(seat, bots[seat].choose_action(dict(view=view, action_templates=view.pop('legal_actions'))))
    game.phase = 'action'; game.acting_players = [game.current_player]
    return game, game.current_player


def _set_hand(game, seat, **cards):
    game.players[seat].resources = {r: cards.get(r.name, 0) for r in Resource}
    for r in Resource:
        game.bank[r] = game.resource_supply - sum(p.resources[r] for p in game.players)
        assert game.bank[r] >= 0


def test_trade_plan_is_bounded_and_acyclic():
    hand = dict(ORE=1, GRAIN=1, WOOL=12)
    bank = dict(ORE=5, GRAIN=5, WOOL=0)
    city = dict(ORE=3, GRAIN=2)
    plan = trade_plan(hand, city, dict(WOOL=4), bank, 3)
    assert plan == [('WOOL', 'GRAIN'), ('WOOL', 'ORE'), ('WOOL', 'ORE')]
    assert not {g for g, _ in plan} & {m for _, m in plan}
    assert trade_plan(hand, city, dict(WOOL=4), bank, 2) is None
    assert trade_plan(hand, city, dict(WOOL=4), dict(bank, ORE=1), 3) is None
    assert trade_plan(hand, city, dict(WOOL=4), bank, 3, given={'ORE'}) is None   # No re-buying.
    assert trade_plan(hand, city, dict(WOOL=4), bank, 3, got={'WOOL'}) is None    # No re-selling.
    settlement = dict(BRICK=1, LUMBER=1, WOOL=1, GRAIN=1)
    funded = dict(BRICK=1, LUMBER=1, WOOL=5)
    assert trade_plan(funded, settlement, dict(WOOL=4), dict(GRAIN=3), 3) == [('WOOL', 'GRAIN')]
    # Never spends a card the purchase itself needs.
    assert trade_plan(dict(funded, WOOL=4), settlement, dict(WOOL=4), dict(GRAIN=3), 3) is None


def test_trade_then_build_macro_completes_funded_city_with_commitment():
    game, seat = _action_position()
    _set_hand(game, seat, ORE=1, GRAIN=1, WOOL=12)
    real = RustGame(game)
    obs = observe(real, seat)
    assert not any(a['type'] == 'build_city' for a in obs['action_templates'])
    vertex = next(x for x, b in obs['view']['buildings'].items() if b['owner'] == seat and b['kind'] == 'SETTLEMENT')
    policy = SearchPolicy(7)
    trades = []
    for _ in range(6):
        frozen = deepcopy(obs)
        action = policy.choose_action(obs)
        assert obs == frozen
        assert signature(action) in {signature(a) for a in obs['action_templates']}
        real.act(seat, action)
        obs = observe(real, seat)
        if action['type'] != 'maritime_trade':
            break
        trades.append(action)
    assert action['type'] == 'build_city' and action['vertex'] == vertex
    assert obs['view']['buildings'][vertex]['kind'] == 'CITY'
    assert len(trades) == 3
    assert not {a['give'] for a in trades} & {a['get'] for a in trades}
    assert policy.macro_choices == 1 and policy.commitments == 3 and policy._plan is None
    assert policy.searches == 1 and policy.simulations == 16
    assert policy.transitions >= 4 and policy.macro_candidates >= 1


def test_commitment_is_dropped_when_live_state_diverges():
    game, seat = _action_position()
    _set_hand(game, seat, ORE=1, GRAIN=1, WOOL=12)
    real = RustGame(game)
    obs = observe(real, seat)
    policy = SearchPolicy(7)
    first = policy.choose_action(obs)
    assert first['type'] == 'maritime_trade' and policy._plan is not None
    # Same turn, but the planned successor never happened: re-search instead.
    assert state_digest(obs) != policy._plan['steps'][0][0]
    policy.choose_action(obs)
    assert policy.commitments == 0 and policy.searches == 2


def test_search_is_deterministic():
    game, seat = _action_position(seed=19)
    _set_hand(game, seat, ORE=2, GRAIN=1, WOOL=6, BRICK=1)
    obs = observe(RustGame(game), seat)
    a, b = SearchPolicy(5), SearchPolicy(5)
    assert a.choose_action(obs) == b.choose_action(obs)
    assert a.cost() == b.cost()


def _view(seat, buildings, knights, distance=3, players=3):
    return dict(you=dict(id=seat), expansions=['cities_knights'], players=[{}] * players,
                buildings={f'v{i}': dict(owner=o, kind=k) for i, (o, k) in enumerate(buildings)},
                knights={f'k{i}': dict(owner=o, level=l, active=a) for i, (o, l, a) in enumerate(knights)},
                barbarian=dict(distance=distance))


def test_barbarian_exposure_is_global():
    # Own defence covers own city, yet Catan loses and this seat ties weakest.
    exposed = _view(0, [(0, 'CITY'), (1, 'CITY'), (1, 'CITY'), (1, 'CITY')],
                    [(0, 'BASIC', True), (1, 'BASIC', True)])
    assert barbarian_term(exposed) < 0
    # An own deficit is harmless when the table's knights hold.
    covered = _view(0, [(0, 'CITY'), (0, 'CITY')], [(0, 'BASIC', True), (1, 'MIGHTY', True)])
    assert barbarian_term(covered) == 0
    # Same position with the rival's knight inactive: only this seat holds a plain city.
    assert barbarian_term(_view(0, [(0, 'CITY'), (0, 'CITY')], [(0, 'BASIC', True), (1, 'MIGHTY', False)])) < 0
    # Metropolises are immune; the rival's city falls instead.
    assert barbarian_term(_view(0, [(0, 'METROPOLIS'), (1, 'CITY')], [])) == 0
    assert barbarian_term(_view(1, [(0, 'METROPOLIS'), (1, 'CITY')], [])) < 0
    # Sole strongest defender of a successful defence.
    assert barbarian_term(_view(0, [(0, 'CITY'), (1, 'CITY')], [(0, 'STRONG', True)])) > 0
    near, far = dict(exposed, barbarian=dict(distance=1)), dict(exposed, barbarian=dict(distance=6))
    assert barbarian_term(near) < barbarian_term(far) < 0
    assert urgency(1) == 1 and urgency(7) < urgency(3)


def test_activation_removes_engine_city_loss_exposure():
    game, seat = _action_position(seed=23)
    _set_hand(game, seat, GRAIN=1)
    vertex = next(v for v in sorted(game.board.vertices) if game._can_build_knight(seat, v))
    game.board.knights[vertex] = Knight(seat)
    real = RustGame(game)
    obs = observe(real, seat)
    assert barbarian_term(obs['view']) < 0  # Every player has an undefended city.
    simulated = public_simulator(obs)
    simulated.act(seat, {'type': 'activate_knight', 'vertex': vertex})
    after = observe(simulated, seat)
    assert barbarian_term(after['view']) == 0
    assert public_value(after) > public_value(obs)


def test_route_race_rewards_award_progress():
    assert route_race_term([6, 6, 3], 1, 0) > route_race_term([5, 6, 3], 1, 0) > route_race_term([4, 6, 3], 1, 0) > 0
    assert route_race_term([2, 6, 3], 1, 0) == 0
    assert route_race_term([4, 2, 1], None, 0) > route_race_term([3, 2, 1], None, 0)
    assert route_race_term([7, 5, 3], 0, 0) > route_race_term([6, 6, 3], 0, 0) == 0


def test_value_terms_are_finite_on_live_positions():
    game, seat = _action_position(scenario='new-shores', players=5, seed=31)
    obs = observe(RustGame(game), seat)
    terms = value_terms(obs)
    assert {'score', 'production', 'route', 'barbarian', 'affordable', 'hand', 'improvement'} <= set(terms)
    assert all(math.isfinite(x) for x in terms.values())


@pytest.mark.parametrize('scenario,players,ck', [('base', 4, True), ('base', 5, False)])
def test_small_budget_search_completes_full_game(scenario, players, ck):
    game = RustGame(SeafarersGame(scenario, players, seed=77, cities_knights=ck, domestic_trade=False))
    policies = [SearchPolicy(3, iterations=4, depth=2)] + [ExpansionBuilder(10 + i) for i in range(1, players)]
    for _ in range(6000):
        if game.winner is not None:
            break
        seat = min(game.acting_players); obs = observe(game, seat)
        frozen = deepcopy(obs) if seat == 0 else None
        action = policies[seat].choose_action(obs)
        assert seat or obs == frozen
        game.act(seat, action)
    assert game.winner is not None
    search = policies[0]
    assert search.searches > 0 and search.simulations == 4 * search.searches
    assert search.transitions > 0 and search.simulator_builds >= search.searches


def test_safe_family_matches_legacy_planner():
    from expansion_methods import SAFE as LEGACY
    assert SAFE == LEGACY


def test_terminal_projection_does_not_require_opponents_hidden_vp():
    game, seat = _action_position(ck=False)
    obs = observe(RustGame(game), seat)
    revealed = deepcopy(obs)
    rival = (seat + 1) % len(obs['view']['players'])
    revealed['view']['players'][rival]['score'] += 2
    assert public_projection(revealed) == public_projection(obs)
    revealed['view']['players'][seat]['score'] += 1
    assert public_projection(revealed) != public_projection(obs)


def test_search_never_executes_chance_or_end_turn(monkeypatch):
    game, seat = _action_position()
    _set_hand(game, seat, ORE=1, GRAIN=1, WOOL=12)
    policy = SearchPolicy(7)
    original = policy._act
    seen = []
    def checked(game, player, action):
        assert player == seat
        assert action['type'] in SAFE and action['type'] != 'end_turn'
        seen.append(action['type'])
        return original(game, player, action)
    monkeypatch.setattr(policy, '_act', checked)
    policy.choose_action(observe(RustGame(game), seat))
    assert 'maritime_trade' in seen and 'build_city' in seen
