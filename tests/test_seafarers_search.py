"""Seafarers rollout search: determinization from public information only, no hidden-information leak,
and the off switch (top_k=1) plays exactly as the room Builder."""
from collections import Counter
from copy import deepcopy
import random

import pytest

pytest.importorskip('catan_engine._catan_native')

from catan_engine.expansion_builder import FOG_POOLS, seafarers_explore
from catan_engine.headless import make_env
from catan_engine.model import Resource, Terrain
from catan_engine.seafarers_search import SearchBuilder, Unsupported, determinize, room_builder


def _positions(scenario, seed, board_seed=None, limit=None, min_turn=0):
    """(env, obs) at the acting seat's own action-phase decisions of a room-Builder game."""
    env = make_env(scenario, 4, board_seed=board_seed)
    env.reset(seed=seed)
    bots = [room_builder(i) for i in range(4)]
    found = 0
    while not env.terminated and not env.truncated:
        actor = env.actor
        obs = env.observe(actor)
        v = obs['view']
        if v['phase'] == 'action' and v['current_player'] == actor and v['turn'] >= min_turn:
            yield env, obs
            found += 1
            if limit is not None and found >= limit:
                return
        env.step(actor, bots[actor].choose_action(obs))


@pytest.mark.parametrize('scenario,board_seed', [('new-shores', 11), ('fog-islands', None),
                                                ('through-the-desert', None)])
def test_determinize_reproduces_the_public_view(scenario, board_seed):
    count = 0
    for _, obs in _positions(scenario, 3, board_seed):
        game = determinize(obs, random.Random(count))  # raises Unsupported on any public mismatch
        assert game.phase == 'action' and game.current_player == obs['view']['you']['id']
        count += 1
    assert count > 50


def _hidden_variant(game, seat, rng):
    """A copy of ``game`` with every piece of hidden information re-drawn but the same public state:
    undiscovered fog permuted, opponents' hands re-dealt (same counts, same per-resource total),
    opponents' development cards and the deck reshuffled together, a new dice stream."""
    other = deepcopy(game)
    hidden = sorted(h for h in other.fog_truth if h not in other.discovered_fog)
    truths = [other.fog_truth[h] for h in hidden]
    while len(set(truths)) > 1 and [other.fog_truth[h] for h in hidden] == truths:
        shuffled = list(truths); rng.shuffle(shuffled)
        other.fog_truth.update(zip(hidden, shuffled))
    opponents = [p for p in other.players if p.id != seat]
    cards = [r for p in opponents for r, n in p.resources.items() for _ in range(n)]
    rng.shuffle(cards)
    for p in opponents:
        take, cards = cards[:p.hand_count], cards[p.hand_count:]
        p.resources = {r: take.count(r) for r in Resource}
    dev = [c for p in opponents for c in p.development] + list(other.development_deck)
    rng.shuffle(dev)
    for p in opponents:
        p.development, dev = dev[:len(p.development)], dev[len(p.development):]
    other.development_deck = dev
    other.rng.seed(rng.random())
    return other


def test_no_hidden_information_leak():
    """Same observation, different hidden truth: identical search decisions, rollouts and determinizations.
    The policy only ever receives the observation, so this also checks the observation carries no truth."""
    checked = changed_truth = 0
    for env, obs in _positions('fog-islands', 5, min_turn=24, limit=6):
        seat = obs['view']['you']['id']
        variant = _hidden_variant(env.game, seat, random.Random(checked))
        if variant.fog_truth != env.game.fog_truth:
            changed_truth += 1
        swapped = deepcopy(env)
        swapped.game = variant
        obs2 = swapped.observe(seat)
        assert obs2 == obs
        a, b = SearchBuilder(9, determinizations=2), SearchBuilder(9, determinizations=2)
        assert a.choose_action(obs) == b.choose_action(obs2)
        assert a.stats == b.stats
        for k in range(3):
            g1, g2 = determinize(obs, random.Random(k)), determinize(obs2, random.Random(k))
            assert g1.native.state() == g2.native.state()  # full native state, hidden parts included
        checked += 1
    assert checked == 6 and changed_truth >= 1


def test_fog_is_drawn_from_the_public_stack():
    """Undiscovered fog in a determinization is exactly the printed stack minus what is discovered."""
    for env, obs in _positions('fog-islands', 5, min_turn=24, limit=1):
        v = obs['view']
        terrains, numbers = FOG_POOLS[('fog-islands', 4)]
        left = Counter(terrains)
        for h in v['layout']['hexes'].values():
            if h.get('fog') is False:
                left[h['terrain']] -= 1
        hidden = [k for k, h in v['layout']['hexes'].items() if h.get('fog') is True]
        assert hidden
        seen_differs = False
        truth = {h: env.game.fog_truth[h] for h in hidden}
        for k in range(10):
            sample = _sampled_fog(obs, k)  # the determinized truth, read where determinize builds the game
            assert Counter(t.name.lower() for t, _ in sample.values()) == +left
            seen_differs |= sample != truth
        assert seen_differs


def _sampled_fog(obs, k):
    from catan_engine import seafarers_search as s
    captured = {}
    original = s.RustGame

    class Capture(original):
        def __init__(self, game):
            captured.update({h: game.fog_truth[h] for h in game.fog_truth if h not in game.discovered_fog})
            super().__init__(game)
    s.RustGame = Capture
    try:
        determinize(obs, random.Random(k))
    finally:
        s.RustGame = original
    return captured


def test_opponent_hands_keep_public_totals():
    for _, obs in _positions('new-shores', 4, 12, min_turn=20, limit=3):
        v = obs['view']; seat = v['you']['id']
        from catan_engine import seafarers_search as s
        captured = []
        original = s.RustGame

        class Capture(original):
            def __init__(self, game):
                captured.append(deepcopy(game.players))
                super().__init__(game)
        s.RustGame = Capture
        try:
            determinize(obs, random.Random(1))
        finally:
            s.RustGame = original
        players = captured[0]
        for p, public in zip(players, v['players']):
            assert p.hand_count == public['public_hand_count']
            assert len(p.development) + len(p.new_development) == public['development_count']
        for r in Resource:
            assert v['bank'][r.name] + sum(p.resources[r] for p in players) == 19


def test_out_of_scope_raises():
    for _, obs in _positions('new-shores', 4, 12, limit=1):
        bad = deepcopy(obs); bad['view']['phase'] = 'roll'
        with pytest.raises(Unsupported):
            determinize(bad, random.Random(0))


def test_off_switch_plays_as_room_builder():
    """top_k=1 never searches: the trace equals the room Builder's (seafarers_explore) on the same seed."""
    def trace(factory):
        env = make_env('fog-islands', 4)
        env.reset(seed=21)
        bots = [factory(i) for i in range(4)]
        out = []
        while not env.terminated and not env.truncated and len(out) < 1500:
            actor = env.actor
            action = bots[actor].choose_action(env.observe(actor))
            out.append(action)
            env.step(actor, action)
        return out, env.fingerprint()
    assert trace(seafarers_explore) == trace(lambda seed: SearchBuilder(seed, top_k=1))


def test_search_is_deterministic():
    for _, obs in _positions('new-shores', 6, 13, min_turn=20, limit=2):
        a, b = SearchBuilder(3, determinizations=2), SearchBuilder(3, determinizations=2)
        assert a.choose_action(obs) == b.choose_action(obs)
        assert a.stats == b.stats


def test_a_won_rollout_outranks_any_unfinished_one():
    from types import SimpleNamespace
    policy = SearchBuilder(0)

    def game(scores, winner):
        return SimpleNamespace(winner=winner, native=SimpleNamespace(scores=lambda reveal: scores))
    won = policy._value(game([10, 4, 5, 6], 0), 0)
    lost = policy._value(game([9, 10, 5, 6], 1), 0)
    assert won > 9 + policy.hand_weight * 7 + policy.prod_weight * 80
    assert lost < 9


def _searched_positions(limit=2):
    """Positions where the capped factory's settings actually search (at least 2 candidates)."""
    found = 0
    for _, obs in _positions('new-shores', 6, 13, min_turn=20):
        probe = SearchBuilder(3, determinizations=1, top_k=4, search_end_turn=False, search_vp_builds=False)
        probe.choose_action(obs)
        if probe.stats['decisions']:
            yield deepcopy(obs)
            found += 1
            if found >= limit:
                return


def test_time_budget_large_is_unchanged():
    """A budget that never runs out decides exactly as no budget."""
    for obs in _searched_positions():
        a = SearchBuilder(3, determinizations=2)
        b = SearchBuilder(3, determinizations=2, time_budget_s=1e9)
        assert a.choose_action(obs) == b.choose_action(obs)
        assert a.stats == b.stats and 'timeouts' not in b.stats


def test_time_budget_zero_plays_the_builder():
    for obs in _searched_positions():
        capped = SearchBuilder(3, time_budget_s=0.0)
        assert capped.choose_action(obs) == seafarers_explore(3).choose_action(obs)
        assert capped.stats['timeouts'] == capped.stats['decisions'] == 1
        assert capped.stats['rollouts'] == 0 and capped.stats['changed'] == 0


def test_time_budget_uses_completed_determinizations_only(monkeypatch):
    """A fake clock that advances 1 s per rollout: a budget of (candidates + 0.5) s completes the first
    determinization and stops inside the second, so the decision equals a 1-determinization search."""
    from types import SimpleNamespace
    from catan_engine import seafarers_search as module
    for obs in _searched_positions():
        reference = SearchBuilder(3, determinizations=1)
        expected = reference.choose_action(obs)
        k = reference.stats['rollouts']
        capped = SearchBuilder(3, determinizations=4, time_budget_s=k + 0.5)
        monkeypatch.setattr(module, 'time', SimpleNamespace(perf_counter=lambda: float(capped.stats['rollouts'])))
        assert capped.choose_action(obs) == expected
        monkeypatch.undo()
        assert capped.stats['timeouts'] == 1 and capped.stats['timeout_determinizations'] == 1
        assert capped.stats['rollouts'] == k + 1
        assert capped.stats['changed'] == reference.stats['changed']


def test_learned_setup_lookahead_plays_and_changes_setup():
    """The learned-setup wrapper around the look-ahead completes a game, still searches in the action phase,
    and picks a different setup settlement than the plain look-ahead on at least one position."""
    from catan_engine.initial_placement_learned import LearnedSetup
    from catan_engine.seafarers_search import seafarers_search_capped_islands, seafarers_search_learned_setup
    env = make_env('new-shores', 4, board_seed=11)
    env.reset(seed=5)
    bots = [seafarers_search_learned_setup(i) for i in range(4)]
    plain = [seafarers_search_capped_islands(i) for i in range(4)]
    assert isinstance(bots[0], LearnedSetup) and isinstance(bots[0].policy, SearchBuilder)
    assert bots[0].time_budget_s == 2.0 and bots[0].island_regions == 'scenario'  # attribute passthrough
    differs = setups = 0
    while not env.terminated and not env.truncated:
        actor = env.actor
        obs = env.observe(actor)
        if obs['action_templates'] and all(a['type'] == 'setup_settlement' for a in obs['action_templates']):
            setups += 1
            action = bots[actor].choose_action(obs)
            differs += plain[actor].choose_action(obs)['vertex'] != action['vertex']
        else:
            action = bots[actor].choose_action(obs)
        env.step(actor, action)
    assert setups == 8 and differs >= 1
    assert env.terminated and env.game.winner is not None
    assert sum(b.stats['decisions'] for b in bots) > 0  # the inner look-ahead searched
    assert all(len(b.log) == 2 for b in bots)


def test_determinize_drops_publicly_played_progress_cards(monkeypatch):
    """Progress cards seen played (room visible_events) never reappear in opponents' hands or the deck."""
    import catan_engine.seafarers_search as ss
    dealt = []
    real = ss.RustGame
    monkeypatch.setattr(ss, 'RustGame', lambda g: dealt.append(g) or real(g))
    checked = 0
    for seed in range(40):
        env = make_env('new-shores', 4, board_seed=11)
        env.reset(seed=seed)
        bots = [room_builder(i) for i in range(4)]
        played = []
        while not env.terminated and not env.truncated and checked < 3:
            actor = env.actor
            obs = env.observe(actor)
            v = obs['view']
            if played and v['phase'] == 'action' and v['current_player'] == actor:
                obs = {**obs, 'view': {**v, 'visible_events': played}}
                dealt.clear()
                determinize(obs, random.Random(len(played)))
                (g,) = dealt
                unseen = Counter(list(g.development_deck)
                                 + [c for p in g.players if p.id != actor for c in p.development])
                own = Counter(v['you']['development_cards'] + v['you']['new_development_cards'])
                gone = Counter(e['action']['card'] for e in played)
                for card in gone:
                    assert unseen[card] + own[card] + gone[card] <= 2
                checked += 1
            action = bots[actor].choose_action(obs)
            if action['type'] == 'play_development' and action['card'] != 'KNIGHT':
                played.append({'step': len(played), 'action': dict(action)})
            env.step(actor, action)
        if checked >= 3:
            break
    assert checked >= 3
