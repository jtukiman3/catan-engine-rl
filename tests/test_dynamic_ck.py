"""Tests for dynamic_ck (C&K / Combined dynamic policies) and its dynamic_objectives wiring."""
from __future__ import annotations

from copy import deepcopy
import random

import pytest

from catan_engine import dynamic_ck, headless
from catan_engine.carbon_policies import ck_carbon, combined_carbon
from catan_engine.dynamic_ck import _compute_regime
from catan_engine.dynamic_objectives import (
    DEFAULT_PRIOR_CK,
    DynamicCKBuilder,
    DynamicCKSearchV3,
    DynamicCKSmartSetup,
    ZERO_THETA_CK,
    ck_dynamic,
    ck_dynamic_policy,
    ck_dynamic_search,
    combined_dynamic,
    combined_dynamic_search,
)
from catan_engine.seafarers_bots import bot_observation

COMBINED_MAPS = ("new-shores", "four-islands", "through-the-desert", "fog-islands", "oceania")


def _make_env(scenario: str, players: int, *, board_seed: int, backend: str = "rust", max_steps: int = 6000):
    return headless.make_env(scenario, players, cities_knights=True, domestic_trade=False, backend=backend,
                             board_seed=board_seed, max_steps=max_steps)


def _play_trace(scenario: str, players: int, factories: list, *, seed: int, board_seed: int):
    env = _make_env(scenario, players, board_seed=board_seed)
    obs = env.reset(seed=seed)
    bots = [fac(seed * 1009 + seat) for seat, fac in enumerate(factories)]
    trace: list[tuple[int, dict]] = []
    while env.actor is not None and not env.truncated:
        actor = env.actor
        action = bots[actor].choose_action(obs)
        trace.append((actor, action))
        obs = env.step(actor, action)["observation"]
    return env, trace, bots


def _play_until(scenario: str, players: int, factories: list, *, seed: int, board_seed: int, stop):
    """Play until ``stop(bots)`` is true or the game ends; returns the bots."""
    env = _make_env(scenario, players, board_seed=board_seed)
    obs = env.reset(seed=seed)
    bots = [fac(seed * 1009 + seat) for seat, fac in enumerate(factories)]
    while env.actor is not None and not env.truncated and not stop(bots):
        actor = env.actor
        obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
    return env, bots


# ---------- 1-2. zero-theta bit identity ----------

def test_ck_zero_theta_bit_identity_3p_4p_5p_6p():
    for players in (3, 4, 5, 6):
        seed, board_seed = 31 + players, 41 + players
        env_ref, trace_ref, _ = _play_trace("base", players, [ck_carbon] * players, seed=seed, board_seed=board_seed)
        env_dyn, trace_dyn, _ = _play_trace(
            "base", players, [lambda s: ck_dynamic_policy(s, theta=ZERO_THETA_CK, mode="ck")] * players,
            seed=seed, board_seed=board_seed)
        assert env_ref.terminated and env_ref.game.winner is not None
        assert env_dyn.terminated and env_dyn.game.winner == env_ref.game.winner
        assert env_dyn.steps == env_ref.steps > 0
        assert trace_dyn == trace_ref


def test_combined_zero_theta_bit_identity_multimap():
    cases = [(scenario, 4) for scenario in ("new-shores", "fog-islands", "through-the-desert", "oceania")]
    cases.append(("new-shores", 6))
    for i, (scenario, players) in enumerate(cases):
        seed, board_seed = 51 + i, 61 + i
        env_ref, trace_ref, _ = _play_trace(scenario, players, [combined_carbon] * players,
                                            seed=seed, board_seed=board_seed)
        env_dyn, trace_dyn, _ = _play_trace(
            scenario, players, [lambda s: ck_dynamic_policy(s, theta=ZERO_THETA_CK, mode="combined")] * players,
            seed=seed, board_seed=board_seed)
        assert env_ref.terminated and env_ref.game.winner is not None, (scenario, players)
        assert env_dyn.terminated and env_dyn.game.winner == env_ref.game.winner, (scenario, players)
        assert env_dyn.steps == env_ref.steps > 0, (scenario, players)
        assert trace_dyn == trace_ref, (scenario, players)


# ---------- 3. hidden information and fog invariance ----------

def _advance_to_ck_midgame(scenario: str, players: int, *, seed: int, board_seed: int):
    env = _make_env(scenario, players, board_seed=board_seed, backend="python")
    obs = env.reset(seed=seed)
    factory = ck_carbon if scenario == "base" else combined_carbon
    bots = [factory(seed * 1009 + i) for i in range(players)]
    while env.actor is not None and not env.truncated:
        actor = env.actor
        game = env.game
        if (game.phase == "action" and game.current_player == actor and game.turn >= 20
                and len(obs["action_templates"]) >= 3):
            opponents = [p for p in game.players if p.id != actor]
            res_pool = [r for p in opponents for r, n in p.resources.items() for _ in range(n)]
            com_pool = [c for p in opponents for c, n in p.commodities.items() for _ in range(n)]
            holders = sum(1 for p in opponents if p.progress_cards)
            fog_ok = True
            if scenario == "fog-islands":
                fog_ok = len({game.fog_truth[h] for h in game.fog_truth if h not in game.discovered_fog}) >= 2
            if (sum(1 for p in opponents if sum(p.resources.values())) >= 2 and len(set(res_pool)) >= 2
                    and len(set(com_pool)) >= 1 and holders >= 1 and fog_ok):
                return env, actor
        obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
    raise AssertionError(f"failed to reach a suitable C&K mid-game state for {scenario}")


def _reshuffle(rng: random.Random, opponents: list, attr: str) -> None:
    """Reshuffle ``attr`` (a name -> count dict) across opponents, keeping each opponent's total."""
    totals = {p.id: sum(getattr(p, attr).values()) for p in opponents}
    pool = [k for p in opponents for k, n in getattr(p, attr).items() for _ in range(n)]
    rng.shuffle(pool)
    idx = 0
    for p in opponents:
        hand = getattr(p, attr)
        for k in hand:
            hand[k] = 0
        for k in pool[idx: idx + totals[p.id]]:
            hand[k] += 1
        idx += totals[p.id]


def _scramble_ck_hidden_state(game, actor: int, seed: int):
    scrambled = deepcopy(game)
    rng = random.Random(seed)
    opponents = [p for p in scrambled.players if p.id != actor]
    before = {p.id: (dict(p.resources), dict(p.commodities), list(p.progress_cards)) for p in opponents}

    # 1. Opponent resources and commodities (per-opponent totals, hence public hand counts, preserved).
    for _ in range(64):
        _reshuffle(rng, opponents, "resources")
        if any(dict(p.resources) != before[p.id][0] for p in opponents):
            break
    assert any(dict(p.resources) != before[p.id][0] for p in opponents)
    _reshuffle(rng, opponents, "commodities")

    # 2. Opponent progress cards: swap each held card with a hidden deck card (counts preserved), then
    #    reshuffle every progress deck.
    changed_cards = False
    for p in opponents:
        for i, card in enumerate(p.progress_cards):
            track = next(t for t, deck in scrambled.progress_decks.items() if deck)
            deck = scrambled.progress_decks[track]
            j = rng.randrange(len(deck))
            if deck[j] != card:
                p.progress_cards[i], deck[j] = deck[j], card
                changed_cards = True
    assert changed_cards
    for deck in scrambled.progress_decks.values():
        rng.shuffle(deck)
    for p in opponents:
        assert len(p.progress_cards) == len(before[p.id][2])
        assert sum(p.resources.values()) + sum(p.commodities.values()) == (
            sum(before[p.id][0].values()) + sum(before[p.id][1].values()))

    # 3. Undiscovered fog (Fog Islands).
    if scrambled.fog_truth:
        keys = sorted(h for h in scrambled.fog_truth if h not in scrambled.discovered_fog)
        orig = [scrambled.fog_truth[k] for k in keys]
        perm = list(orig)
        for _ in range(64):
            rng.shuffle(perm)
            if perm != orig:
                break
        for k, val in zip(keys, perm):
            scrambled.fog_truth[k] = val
        assert scrambled.fog_truth != game.fog_truth
        assert scrambled.discovered_fog == game.discovered_fog

    assert scrambled.players[actor].resources == game.players[actor].resources
    assert scrambled.players[actor].commodities == game.players[actor].commodities
    assert scrambled.players[actor].progress_cards == game.players[actor].progress_cards
    return scrambled


def test_ck_and_combined_hidden_info_and_fog_invariance():
    cases = (("base", "ck", 4, 5, 19, ("base",)),
             ("fog-islands", "combined", 4, 7, 29, ("base", "fog-islands")),
             ("new-shores", "combined", 4, 9, 31, ("base", "new-shores")))
    for scenario, mode, players, seed, board_seed, value_scenarios in cases:
        env, actor = _advance_to_ck_midgame(scenario, players, seed=seed, board_seed=board_seed)
        scrambled = _scramble_ck_hidden_state(env.game, actor, seed=seed + 100)
        obs1 = {**bot_observation(env.game, actor), "step": env.steps}
        obs2 = {**bot_observation(scrambled, actor), "step": env.steps}
        assert obs1 == obs2, scenario  # nothing hidden reaches the observation

        b1 = DynamicCKBuilder(202, theta=DEFAULT_PRIOR_CK, mode=mode)
        b2 = DynamicCKBuilder(202, theta=DEFAULT_PRIOR_CK, mode=mode)
        assert b1.choose_action(deepcopy(obs1)) == b2.choose_action(deepcopy(obs2)), scenario

        s1 = DynamicCKSearchV3(DynamicCKBuilder(202, theta=DEFAULT_PRIOR_CK, mode=mode), 202, iterations=8, depth=2,
                               ck_value_scenarios=value_scenarios)
        s2 = DynamicCKSearchV3(DynamicCKBuilder(202, theta=DEFAULT_PRIOR_CK, mode=mode), 202, iterations=8, depth=2,
                               ck_value_scenarios=value_scenarios)
        assert s1.choose_action(deepcopy(obs1)) == s2.choose_action(deepcopy(obs2)), scenario
        assert s1.searches == s2.searches
        if scenario != "fog-islands":
            assert s1.searches == 1, scenario  # the position is in search scope, so PUCT really ran


# ---------- 4. wired factories: completion and determinism ----------

def _factory_games(scenario: str, players: int, name: str, *, seed: int, board_seed: int) -> list[dict]:
    carbon = "ck_carbon" if scenario == "base" else "combined_carbon"
    lineup = [f"catan_engine.dynamic_objectives:{name}"] + [f"catan_engine.carbon_policies:{carbon}"] * (players - 1)
    return [headless.play_game(seed, lineup, scenario=scenario, cities_knights=True, domestic_trade=False,
                               backend="rust", board_seed=board_seed, max_steps=6000, stats=False)
            for _ in range(2)]


def _strip(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "seconds"}


@pytest.mark.parametrize("name", ["ck_dynamic", "ck_dynamic_search"])
def test_ck_factories_determinism_and_multimap_smoke(name):
    for players in (3, 4, 6):
        row1, row2 = _factory_games("base", players, name, seed=70 + players, board_seed=80 + players)
        assert row1["error"] is None, (name, players, row1["error"])
        assert row1["outcome"] == "completed" and row1["winner"] is not None, (name, players)
        assert _strip(row1) == _strip(row2), (name, players)


@pytest.mark.parametrize("name", ["combined_dynamic", "combined_dynamic_search"])
def test_combined_factories_determinism_and_multimap_smoke(name):
    for i, scenario in enumerate(COMBINED_MAPS):
        row1, row2 = _factory_games(scenario, 4, name, seed=90 + i, board_seed=100 + i)
        assert row1["error"] is None, (name, scenario, row1["error"])
        assert row1["outcome"] == "completed" and row1["winner"] is not None, (name, scenario)
        assert _strip(row1) == _strip(row2), (name, scenario)


def test_wired_factories_build_expected_policies():
    for factory, inner, mode in ((ck_dynamic, DynamicCKBuilder, "ck"), (ck_dynamic_search, DynamicCKSearchV3, "ck"),
                                 (combined_dynamic, DynamicCKBuilder, "combined"),
                                 (combined_dynamic_search, DynamicCKSearchV3, "combined")):
        bot = factory(3)
        assert isinstance(bot, DynamicCKSmartSetup) and isinstance(bot.policy, inner)
        assert bot.mode == mode
        body = bot.policy if inner is DynamicCKBuilder else bot.policy.builder
        assert body.mode == mode and body.scenario is None
        assert bot.shield_weight == body.theta[6] != 0.0
    import json
    from catan_engine.dynamic_objectives import CK_SEARCH_PATH, COMBINED_SEARCH_PATH
    def _expected_vck(path, default):
        if not path.exists():
            return default
        data = json.loads(path.read_text())
        src = data.get("search") if isinstance(data.get("search"), dict) else data
        return bool(src.get("use_ck_value", default))
    assert ck_dynamic_search(3).policy.use_ck_value is _expected_vck(CK_SEARCH_PATH, True)
    assert combined_dynamic_search(3).policy.use_ck_value is _expected_vck(COMBINED_SEARCH_PATH, False)


# ---------- 5. search margin fast path and V_ck scenario guard ----------

class _CountingEvaluator:
    def __init__(self):
        self.calls = 0

    def __call__(self, game, seat):
        self.calls += 1
        return 0.0


def _search_seat(mode: str, **options):
    def factory(seed):
        body = DynamicCKBuilder(seed, theta=DEFAULT_PRIOR_CK, mode=mode)
        return DynamicCKSmartSetup(DynamicCKSearchV3(body, seed, **options), seed,
                                   "ck-builder" if mode == "ck" else "combined-builder-random", mode=mode,
                                   shield_weight=body.theta[6])
    return factory


def test_ck_search_v3_margin_and_scenario_value_guard(monkeypatch):
    # search_margin > 0 skips PUCT when the Builder's choice clearly dominates.
    _env, bots = _play_until("base", 4, [_search_seat("ck", search_margin=0.5)] + [ck_carbon] * 3,
                             seed=12, board_seed=14, stop=lambda b: b[0].policy.fast_paths >= 1
                             and b[0].policy.searches >= 1)
    assert bots[0].policy.fast_paths > 0

    fake = _CountingEvaluator()
    monkeypatch.setattr(dynamic_ck, "_get_ck_evaluator", lambda: fake)

    # Default ck_value_scenarios=("base",): V_ck is applied on Base C&K 4p ...
    _env, bots = _play_until("base", 4, [_search_seat("ck", iterations=8, depth=2)] + [ck_carbon] * 3,
                             seed=12, board_seed=14, stop=lambda b: b[0].policy.searches >= 2)
    assert bots[0].policy.searches >= 2 and fake.calls > 0
    assert bots[0].policy.ck_value_errors == 0

    # ... but skipped on Combined New Shores even though use_ck_value is on and PUCT runs.
    fake.calls = 0
    _env, bots = _play_until("new-shores", 4,
                             [_search_seat("combined", iterations=8, depth=2, use_ck_value=True)]
                             + [combined_carbon] * 3,
                             seed=12, board_seed=14, stop=lambda b: b[0].policy.searches >= 2)
    assert bots[0].policy.searches >= 2 and fake.calls == 0

    # Explicit opt-in applies it on New Shores.
    _env, bots = _play_until("new-shores", 4,
                             [_search_seat("combined", iterations=8, depth=2, use_ck_value=True,
                                           ck_value_scenarios=("base", "new-shores"))] + [combined_carbon] * 3,
                             seed=12, board_seed=14, stop=lambda b: b[0].policy.searches >= 2)
    assert fake.calls > 0

    # Fog Islands / Oceania are out of search scope: the seat plays exactly like the dynamic Builder.
    for i, scenario in enumerate(("fog-islands", "oceania")):
        fake.calls = 0
        body_only = [lambda s: ck_dynamic_policy(s, theta=DEFAULT_PRIOR_CK, mode="combined")] + [combined_carbon] * 3
        searching = [_search_seat("combined", iterations=8, depth=2, use_ck_value=True,
                                  ck_value_scenarios=("base", scenario))] + [combined_carbon] * 3
        env_ref, trace_ref, _ = _play_trace(scenario, 4, body_only, seed=20 + i, board_seed=30 + i)
        env_s, trace_s, bots = _play_trace(scenario, 4, searching, seed=20 + i, board_seed=30 + i)
        assert env_s.terminated and env_s.game.winner is not None, scenario
        assert bots[0].policy.searches == 0 and bots[0].policy.fast_paths == 0, scenario
        assert fake.calls == 0, scenario
        assert trace_s == trace_ref, scenario


# ---------- 6. paired-turn comeback round gate ----------

def _paired_6p_view():
    """A real 6p paired-turn C&K view where ``turn`` has run ahead of the dice-roll count."""
    env = _make_env("base", 6, board_seed=7)
    obs = env.reset(seed=3)
    bots = [ck_carbon(3 * 1009 + i) for i in range(6)]
    while env.actor is not None and not env.truncated:
        v = obs["view"]
        rolls = v["roll_stats"]["total"]
        if v["phase"] == "action" and 6 <= rolls < 36 <= v["turn"]:
            return deepcopy(v)
        actor = env.actor
        obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
    raise AssertionError("no paired-turn view with turn >= 6n and rolls < 6n")


def _trailing(v: dict, deficit: int = 3) -> dict:
    v = deepcopy(v)
    seat = v["you"]["id"]
    for p in v["players"]:
        p["score"] = p["visible_score"] = 2 if p["id"] == seat else 2 + deficit
    return v


def test_paired_turn_roll_gate():
    v = _trailing(_paired_6p_view())
    n = len(v["players"])
    assert n == 6 and v["paired_turn"] is not None
    assert v["turn"] >= 6 * n > v["roll_stats"]["total"]

    # Raw ``turn`` says round 6+, but fewer than 6 rounds of dice were rolled: the comeback gate stays shut.
    early = _compute_regime(v)
    assert early["trail_swing"] == 0.0 and early["trail_engine"] == 0.0

    # Once 6n dice rolls have happened it opens.
    late = deepcopy(v)
    late["roll_stats"]["total"] = 6 * n
    regime = _compute_regime(late)
    assert regime["trail_swing"] + regime["trail_engine"] > 0.0

    # Without roll_stats the gate falls back to ``turn``.
    legacy = deepcopy(v)
    del legacy["roll_stats"]
    regime = _compute_regime(legacy)
    assert regime["trail_swing"] + regime["trail_engine"] > 0.0
    legacy["turn"] = 6 * n - 1
    regime = _compute_regime(legacy)
    assert regime["trail_swing"] == 0.0 and regime["trail_engine"] == 0.0
