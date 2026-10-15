# Cities & Knights Progress-Card Play Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the expansion Builder (and, through inheritance, the expansion MCTS) choose progress-card parameters and timing deliberately, then measure the gain with the experiment framework against the current flat-scoring Builder.

**Architecture:** Today `_Context.score` in `src/catan_engine/expansion_builder.py` returns the flat weight `w['card']` (2.5) for every `play_progress` template, so Inventor hex pairs, Alchemist dice, Merchant Fleet material and every other card choice are decided by the random tie-break, and every card is played the turn it is drawn. A new pure module `src/catan_engine/expansion_cards.py` scores each template from public information (board, buildings, knights, public hand counts, own hand and purchase targets). The Builder gains a `card_policy` switch with three values: `flat` (today's behaviour, kept as the control arm), `scored` (choice quality) and `timed` (choice quality plus hold rules). Three factories expose the arms to the experiment framework. Two paired experiments measure each rung; a rerun of the existing card-value spec shows the effect columns move for both bots.

**Tech Stack:** Python 3.14, pytest, the repo's `catan_engine` package run with `PYTHONPATH=src`, `python -m catan_engine.experiments` (docs/EXPERIMENTS.md), `scripts/rank_ck_cards.py`.

**Spec:** No separate spec file. The diagnosis and design are in the Background section below; the evidence is `docs/benchmarks/ck-card-value-2026-10-15.md` and its ranking table.

## Background (the diagnosis this plan acts on)

- `src/catan_engine/expansion_builder.py:260-261`: `play_progress` and `play_development` both score `w['card']` whatever the card or its parameters. `choose_action` takes `max(score, rng.random())`, so among the templates of one card the choice is uniform random.
- `src/catan_engine/expansion_builder.py:271`: `progress_choice` follow-ups without `count` (Spy card pick, Deserter placement, Commercial Harbor return, choosing which own knight a rival's Deserter removes) fall to the catch-all 0.1, so they are random too.
- Timing: 2.5 beats `end_turn` and `roll` (both 0), so a card is always played on the turn it is drawn.
- `src/catan_engine/expansion_mcts.py:411-412`: card plays are outside `SAFE`, so `SearchPolicy` returns the Builder baseline's choice. Both bots share the card policy; fixing the Builder fixes both.
- Measured consequences (480 games, 2026-10-15): Inventor pip delta -0.05 per play, Alchemist 1.04 cards per play, Merchant Fleet 0.19 trades per play, Diplomat removes an own route 23% of the time.
- The engine enumerates one template per legal choice (`src/catan_engine/seafarers.py:591-690`): Alchemist 36 dice pairs, Inventor every pair of hexes numbered 3, 4, 5, 9, 10, 11, Merchant Fleet 8 materials, and so on. Progress-card hand limit is four; drawing a fifth forces a discard (`seafarers.py:1562`).

Scoring design, all in the Builder's score units (`w['card']` = 2.5 is the base a play had before):

| Card | Template choice rule |
|---|---|
| Alchemist (dice) | own cards on that total minus half the mean rival cards; total 7 penalised |
| Inventor (hex pair) | half of (own building-weighted pip gain minus mean rival gain) |
| Merchant Fleet (material) | half the number of 2:1 trades the surplus of that material allows, zero if the rate is already 2:1 |
| Resource Monopoly (resource) | shortfall of that resource for a purchase target plus rival production pips / 10 |
| Trade Monopoly (commodity) | shortfall for an improvement plus rival city production pips / 5 |
| Merchant (hex) | a quarter of the cards held of that hex's resource, zero if the rate is already 2:1 |
| Bishop (hex) | the Builder's existing robber-placement score / 5 plus 0.3 per rival with cards on the hex |
| Crane (track) | the existing `improve_city` score for that track, plus 0.5 |
| Medicine (vertex) | the existing `build_city` score for that vertex, plus 0.5 |
| Spy / Master Merchant / Deserter (player) | most progress cards and score / largest hand / strongest knights |
| Diplomat (edge) | rival route 0.2, Longest Route holder's route 0.5, own route -0.5 |
| Smith (vertices) | 0.5 per promotion |
| Spy card pick | fixed rank from the benchmark's benefit-per-play order |
| Deserter placement | next to an own city 1.0, elsewhere 0.5, decline -1 |
| Knight lost to a rival's Deserter | give up the weakest, inactive first |

Hold rules (`timed` only, never when four cards are held): Warlord waits for two inactive knights (one if the barbarians are within 2); Resource Monopoly waits while rivals hold fewer cards than there are rivals, and otherwise until they hold 3 each on average unless the resource is needed now; Merchant Fleet and Alchemist wait until the best template has a positive bonus (Alchemist: at least two own cards); Road Building waits until some adjacent empty edge has a positive route value. A held template scores -1, below `end_turn`.

## Global Constraints

- Work on branch `ck-card-play` from `main`. Commit after each task, staging only the files named in that task. Other sessions may hold uncommitted files in this tree (`docs/TRADER.md`, `src/catan_engine/trade_acceptance_audit.py`, `scripts/pilot_trade_acceptance.py`, three test files): never `git add -A`, never touch them.
- Run everything from the repo root with `PYTHONPATH=src`. Full check before every commit: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py tests/test_expansion_mcts_v2.py tests/test_cities_knights_progress.py -q`.
- Public information only: scoring reads the observation's `view` and `action_templates`. Never read hidden decks, rival hands or engine RNG. `tests/test_expansion_builder.py::test_private_state_does_not_change_policy_input_or_choice` must keep passing.
- `DEFAULT_WEIGHTS` keeps exactly its eight keys so existing expansion-Builder checkpoints stay loadable (`ExpansionBuilder.__init__` rejects any other key set).
- `_Context(obs, weights)` with two arguments keeps working (default `card_policy='timed'`): `expansion_mcts.py` constructs it that way.
- Policy names for experiments: `catan_engine.expansion_builder:flat_cards`, `catan_engine.expansion_builder:scored_cards`, `catan_engine.expansion_builder:timed_cards`. The default `ExpansionBuilder` is `timed` once Task 6 lands.
- Experiment rules for every spec: `scenario base, players 4, cities_knights true, target_vp null, domestic_trade true, turn_rule paired, max_steps 5000`, `boards.mode random`, `seating all_rotations`, `backend python`, `record.replays true`, `decision_timing true`. Runs are official only when `src/` is clean and the spec is committed, so commit before running.
- Pre-registered decision rules (Tasks 5, 7, 8): an arm is "detected better" when the report's head-to-head win-rate difference has a board-bootstrap 95% interval entirely above zero; "not worse" when the point estimate is at least zero. Effect targets on the scored arm: Inventor `pip_delta` at least +1.0, Alchemist `produced` at least 2.5, Merchant Fleet `trades` at least 0.5 per play. Default promotion: `timed` if not worse than `scored`, else `scored` if not worse than `flat`, else `flat`.

## Review Focus

1. A position where the acting seat has no buildings on any numbered hex, or there are no rivals with buildings: yield and pip tables are all zero and rival means divide by the rival count, never by zero. Tested in Task 2 (`test_rival_mean_with_no_rival_buildings`).
2. The robber sits on an own hex: Alchemist must not count that hex's yield. Tested in Task 2 (`test_alchemist_ignores_robber_hex`).
3. A card whose templates all score equally (Engineer, Irrigation) must still be played, not held or dropped. Tested in Task 4 (`test_equal_templates_are_still_played`).
4. Four progress cards in hand: no hold rule may apply, or the fifth draw forces a discard. Tested in Task 6 (`test_hand_limit_overrides_hold`).
5. Scoring must not mutate the observation (the Builder returns a deepcopy of the chosen template and the whole-game test asserts `obs == before`). Tested in Task 1 by keeping `test_complete_expansion_games` green and in Task 4 (`test_choose_action_leaves_observation_unchanged`).

---

### Task 1: Card-policy switch, pure helpers and the three factories

**Files:**
- Create: `src/catan_engine/expansion_cards.py`
- Modify: `src/catan_engine/expansion_builder.py:12-37` (imports, `LEVELS`, `__init__`), `:45-49` (`choose_action` context), `:74-78` (`_Context.__init__`), `:257-261` (`score` dispatch)
- Create: `tests/test_expansion_cards.py`

**Interfaces:**
- Consumes: `_Context` fields `view`, `w`, `seat`, `hand`, `hexes`, `buildings`, `own`, `adj`, `knights`, `connected`, `targets`, and methods `score(action)`, `route_value(eid)`.
- Produces: `expansion_cards.CARD_POLICIES`, `LEVELS`, `MAX_HELD`, `pips(number)`, `rivals(context)`, `rival_mean(values, context)`, `cards_per_roll(building, terrain)`, `yield_by_total(context) -> {total: [cards per seat]}`, `pip_delta(context, hex_a, hex_b) -> [delta per seat]`, `need(context, material) -> int`, `surplus(context, material) -> int`, `rival_production(context, material) -> int`, `card_score(context, action) -> float`, `choice_bonus(context, action) -> float`, `followup_score(context, action) -> float`, `held(context, action) -> bool`; `ExpansionBuilder(seed, weights=None, card_policy='timed')`; `_Context(obs, weights, card_policy='timed')` with new fields `card_policy`, `templates`, `rates`; factories `flat_cards(seed)`, `scored_cards(seed)`, `timed_cards(seed)`.

- [ ] **Step 1: Create the branch**

```bash
git checkout -b ck-card-play main
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_expansion_cards.py`:

```python
"""Progress-card choice and timing scores of the expansion Builder (public information only)."""
from copy import deepcopy

import pytest

from catan_engine.expansion_builder import ExpansionBuilder, DEFAULT_WEIGHTS, _Context, flat_cards, scored_cards, timed_cards
from catan_engine.expansion_cards import (CARD_POLICIES, card_score, followup_score, held, need, pip_delta, pips,
                                          rival_mean, rival_production, surplus, yield_by_total)
from catan_engine.model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Route, RouteKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def game_with(*cards, phase='action'):
    """A 3-player base C&K game at seat 0's turn, with the given progress cards and nothing else."""
    game = SeafarersGame('base', 3, seed=31, cities_knights=True)
    game.phase, game.current_player, game.acting_players, game.turn = phase, 0, [0], 6
    game.players[0].progress_cards = list(cards)
    game.barbarians_have_attacked = True
    desert = next(h for h in game.board.hexes.values() if h.terrain.name == 'DESERT')
    game.board.robber_hex = desert.id
    return game


def hex_numbered(game, number, exclude=()):
    return next(h for h in game.board.hexes.values() if h.number == number and h.id not in exclude)


def give(game, seat, **materials):
    for name, count in materials.items():
        store = game.players[seat].resources if name in Resource.__members__ else game.players[seat].commodities
        bank = game.bank if name in Resource.__members__ else game.commodity_bank
        key = Resource[name] if name in Resource.__members__ else Commodity[name]
        store[key] += count
        bank[key] -= count


def context(game, seat=0, card_policy='timed'):
    return _Context(bot_observation(game, seat), DEFAULT_WEIGHTS, card_policy)


def progress_templates(game, seat=0, card=None):
    return [a for a in bot_observation(game, seat)['action_templates']
            if a['type'] == 'play_progress' and (card is None or a['card'] == card)]


def test_card_policy_values_and_factories():
    assert CARD_POLICIES == ('flat', 'scored', 'timed')
    assert ExpansionBuilder(1).card_policy == 'timed'
    assert flat_cards(1).card_policy == 'flat'
    assert scored_cards(1).card_policy == 'scored'
    assert timed_cards(1).card_policy == 'timed'
    with pytest.raises(ValueError):
        ExpansionBuilder(1, card_policy='random')


def test_flat_policy_scores_every_progress_template_equally():
    game = game_with('INVENTOR')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    ctx = context(game, card_policy='flat')
    scores = {ctx.score(a) for a in progress_templates(game)}
    assert scores == {DEFAULT_WEIGHTS['card']}


def test_helpers_on_a_bare_board():
    game = game_with('INVENTOR')
    ctx = context(game)
    assert pips(None) == pips(7) == 0 and pips(6) == pips(8) == 5 and pips(2) == 1
    assert all(sum(row) == 0 for row in yield_by_total(ctx).values())
    assert ctx.rates == {} and ctx.templates == bot_observation(game, 0)['action_templates']
    assert need(ctx, 'ORE') == 0 and surplus(ctx, 'ORE') == 0 and rival_production(ctx, 'ORE') == 0
    for a in progress_templates(game):
        assert card_score(ctx, a) == DEFAULT_WEIGHTS['card']
        assert held(ctx, a) is False
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py -q`
Expected: FAIL at import with `ImportError: cannot import name 'flat_cards'` (or `No module named 'catan_engine.expansion_cards'`).

- [ ] **Step 4: Create the pure module**

Create `src/catan_engine/expansion_cards.py`:

```python
"""Progress-card choice and timing scores for the expansion Builder.

Public information only: the board, buildings, knights, every seat's public
hand count, and the Builder's own hand and purchase targets. Scores are in the
Builder's units; ``weights['card']`` (2.5) is the flat value every play had
before 2026-10-15, when the choice among a card's templates was random.
"""

RESOURCE_TERRAIN = dict(hills='BRICK', forest='LUMBER', pasture='WOOL', fields='GRAIN', mountains='ORE')
COMMODITY_TERRAIN = dict(forest='PAPER', pasture='CLOTH', mountains='COIN')
LEVELS = dict(BASIC=1, STRONG=2, MIGHTY=3)
CARD_POLICIES = ('flat', 'scored', 'timed')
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


def card_score(context, action):
    """Full Builder score of one ``play_progress`` template."""
    return context.w['card'] + choice_bonus(context, action)


def choice_bonus(context, action):
    """Bonus over the flat card weight that orders the templates of one card. Filled in by card from Task 2."""
    return 0.0


def followup_score(context, action):
    """Score of a ``progress_choice`` template (Spy pick, Deserter placement or removal, Commercial Harbor return)."""
    return 0.1


def held(context, action):
    """Timing: True when this template should wait for a better moment (``timed`` policy only). Filled in by Task 6."""
    return False
```

- [ ] **Step 5: Wire the switch into the Builder**

In `src/catan_engine/expansion_builder.py` replace the import block and constants (lines 12-27) so `LEVELS` comes from the new module and the card functions are imported:

```python
from .expansion_cards import CARD_POLICIES, LEVELS, card_score, followup_score, held
from .expansion_tactics import immediate_win

VERSION = 1
DEFAULT_WEIGHTS = dict(production=1.0, settlement=7.0, city=8.0, route=3.0,
                       defense=5.0, improvement=5.0, card=2.5, island=3.0)
COSTS = {
    'build_settlement': dict(BRICK=1, LUMBER=1, WOOL=1, GRAIN=1),
    'build_city': dict(ORE=3, GRAIN=2),
    'ROAD': dict(BRICK=1, LUMBER=1), 'SHIP': dict(LUMBER=1, WOOL=1),
    'build_knight': dict(WOOL=1, ORE=1), 'promote_knight': dict(WOOL=1, ORE=1),
    'activate_knight': dict(GRAIN=1), 'buy_development': dict(WOOL=1, GRAIN=1, ORE=1),
}
TERRAIN = dict(hills='BRICK', forest='LUMBER', pasture='WOOL', fields='GRAIN', mountains='ORE')
```

(Delete the old `LEVELS = dict(BASIC=1, STRONG=2, MIGHTY=3)` line; the name is still exported through the import.)

Replace `ExpansionBuilder.__init__`:

```python
    def __init__(self, seed=0, weights=None, card_policy='timed'):
        self.rng = random.Random(seed)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            if set(weights) != set(DEFAULT_WEIGHTS) or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
                raise ValueError('invalid expansion Builder weights')
            self.weights.update(weights)
        if card_policy not in CARD_POLICIES:
            raise ValueError(f'card_policy must be one of {CARD_POLICIES}')
        self.card_policy = card_policy
```

In `choose_action` change the context line to:

```python
        context = _Context(observation, self.weights, self.card_policy)
```

Replace the start of `_Context.__init__` (first three lines of the method) with:

```python
    def __init__(self, obs, weights, card_policy='timed'):
        self.view, self.w, self.card_policy = obs['view'], weights, card_policy
        self.templates = obs['action_templates']
        self.rates = {a['give']: a['ratio'] for a in self.templates if a['type'] == 'maritime_trade'}
        v = self.view
```

Replace the two card lines in `_Context.score` (`if t in ('play_progress', 'play_development'): return w['card']`) with:

```python
        if t == 'play_development':
            return w['card']
        if t == 'play_progress':
            if self.card_policy == 'flat':
                return w['card']
            if self.card_policy == 'timed' and held(self, a):
                return -1
            return card_score(self, a)
        if t == 'progress_choice':
            return followup_score(self, a) if self.card_policy != 'flat' else 0.1
```

Append the factories at the end of the module:

```python
def flat_cards(seed):
    """Behaviour before 2026-10-15: every progress-card template scores the flat card weight."""
    return ExpansionBuilder(seed, card_policy='flat')


def scored_cards(seed):
    """Per-template choice scores (expansion_cards.card_score), no hold rules."""
    return ExpansionBuilder(seed, card_policy='scored')


def timed_cards(seed):
    """Choice scores plus hold rules (expansion_cards.held); the default ExpansionBuilder."""
    return ExpansionBuilder(seed, card_policy='timed')
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py tests/test_expansion_mcts_v2.py tests/test_cities_knights_progress.py -q`
Expected: all PASS. If `test_expansion_mcts_v2.py` fails on `_Context`, grep `expansion_mcts.py` for `_Context(` and confirm the call still passes two positional arguments.

- [ ] **Step 7: Commit**

```bash
git add src/catan_engine/expansion_cards.py src/catan_engine/expansion_builder.py tests/test_expansion_cards.py
git commit -m "Expansion Builder: card_policy switch with flat, scored and timed factories

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 2: Alchemist dice and Inventor swaps

**Files:**
- Modify: `src/catan_engine/expansion_cards.py` (`choice_bonus`)
- Test: `tests/test_expansion_cards.py`

**Interfaces:**
- Consumes: `yield_by_total`, `pip_delta`, `rival_mean` from Task 1.
- Produces: `choice_bonus` handling `ALCHEMIST` (`action['dice']`) and `INVENTOR` (`action['hex_a']`, `action['hex_b']`).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_expansion_cards.py`:

```python
def test_alchemist_picks_the_total_that_pays_the_most():
    game = game_with('ALCHEMIST', phase='roll')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.CITY)
    ctx = context(game)
    table = yield_by_total(ctx)
    assert table[3][0] == 2
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['type'] == 'play_progress' and action['card'] == 'ALCHEMIST'
    # The city's vertex may touch a second numbered hex; the chosen total must be a best one.
    assert table[sum(action['dice'])][0] == max(row[0] for row in table.values()) >= 2


def test_alchemist_never_chooses_seven():
    game = game_with('ALCHEMIST', phase='roll')
    ctx = context(game)
    sevens = [a for a in progress_templates(game) if sum(a['dice']) == 7]
    assert sevens and all(card_score(ctx, a) < DEFAULT_WEIGHTS['card'] for a in sevens)


def test_alchemist_ignores_robber_hex():
    game = game_with('ALCHEMIST', phase='roll')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.CITY)
    game.board.robber_hex = three.id
    assert yield_by_total(context(game))[3][0] == 0


def test_alchemist_discounts_totals_that_feed_rivals():
    game = game_with('ALCHEMIST', phase='roll')
    three, nine = hex_numbered(game, 3), hex_numbered(game, 9)
    own_three = next(v for v in three.vertices if v not in nine.vertices)
    own_nine, rival_nine = [v for v in nine.vertices if v not in three.vertices][:2]
    game.board.buildings[own_three] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[own_nine] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[rival_nine] = Building(1, BuildingKind.CITY)
    ctx = context(game)
    on_three = next(a for a in progress_templates(game) if sum(a['dice']) == 3)
    on_nine = next(a for a in progress_templates(game) if sum(a['dice']) == 9)
    assert card_score(ctx, on_three) > card_score(ctx, on_nine)


def test_rival_mean_with_no_rival_buildings():
    game = game_with('INVENTOR')
    ctx = context(game)
    assert rival_mean([5, 0, 0], ctx) == 0.0
    assert rival_mean([0, 2, 4], ctx) == 3.0


def test_pip_delta_counts_buildings_on_both_hexes():
    game = game_with('INVENTOR')
    three, nine = hex_numbered(game, 3), hex_numbered(game, 9)
    own = next(v for v in three.vertices if v not in nine.vertices)
    rival = next(v for v in nine.vertices if v not in three.vertices)
    game.board.buildings[own] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[rival] = Building(1, BuildingKind.CITY)
    delta = pip_delta(context(game), three.id, nine.id)
    assert delta == [2, -4, 0]


def test_inventor_takes_the_best_swap_for_itself():
    game = game_with('INVENTOR')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    ctx = context(game)
    templates = progress_templates(game)
    best = max(pip_delta(ctx, a['hex_a'], a['hex_b'])[0] for a in templates)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'INVENTOR'
    assert best > 0 and pip_delta(ctx, action['hex_a'], action['hex_b'])[0] == best
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py -q -k "alchemist or inventor or pip_delta"`
Expected: `test_alchemist_picks_the_total_that_pays_the_most`, `test_alchemist_never_chooses_seven`, `test_alchemist_discounts_totals_that_feed_rivals` and `test_inventor_takes_the_best_swap_for_itself` FAIL (random dice or swap); the helper tests pass already.

- [ ] **Step 3: Implement the two bonuses**

Replace `choice_bonus` in `src/catan_engine/expansion_cards.py`:

```python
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
    return 0.0
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/catan_engine/expansion_cards.py tests/test_expansion_cards.py
git commit -m "Expansion Builder: choose Alchemist dice and Inventor swaps by production

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 3: Merchant Fleet, Resource Monopoly, Trade Monopoly and Merchant

**Files:**
- Modify: `src/catan_engine/expansion_cards.py` (`choice_bonus`)
- Test: `tests/test_expansion_cards.py`

**Interfaces:**
- Consumes: `need`, `surplus`, `rival_production`, `context.rates`, `context.hand`.
- Produces: `choice_bonus` handling `MERCHANT_FLEET` (`action['material']`), `RESOURCE_MONOPOLY` (`action['resource']`), `TRADE_MONOPOLY` (`action['commodity']`), `MERCHANT` (`action['hex']`).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_expansion_cards.py`:

```python
def test_merchant_fleet_picks_the_material_in_surplus():
    game = game_with('MERCHANT_FLEET')
    give(game, 0, LUMBER=6)
    ctx = context(game)
    assert ctx.rates['LUMBER'] == 4 and surplus(ctx, 'LUMBER') == 5
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'MERCHANT_FLEET' and action['material'] == 'LUMBER'


def test_merchant_fleet_gains_nothing_where_the_rate_is_already_two():
    game = game_with('MERCHANT_FLEET')
    give(game, 0, LUMBER=6)
    ctx = context(game)
    ctx.rates['LUMBER'] = 2
    fleet = next(a for a in progress_templates(game) if a['material'] == 'LUMBER')
    assert card_score(ctx, fleet) == DEFAULT_WEIGHTS['card']


def test_resource_monopoly_targets_what_rivals_produce_and_we_need():
    game = game_with('RESOURCE_MONOPOLY')
    mountains = next(h for h in game.board.hexes.values() if h.terrain.name == 'MOUNTAINS' and h.number in (6, 8))
    game.board.buildings[mountains.vertices[0]] = Building(1, BuildingKind.CITY)
    game.board.buildings[mountains.vertices[2]] = Building(2, BuildingKind.SETTLEMENT)
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS' and h.id != mountains.id)
    game.board.buildings[next(v for v in fields.vertices if v not in mountains.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 1, ORE=3, GRAIN=3)
    give(game, 2, ORE=3, GRAIN=3)
    ctx = context(game)
    assert rival_production(ctx, 'ORE') >= 10  # 5 pips from the city and 5 from the settlement, plus any second mountains hex they touch
    assert need(ctx, 'ORE') == 3
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'RESOURCE_MONOPOLY' and action['resource'] == 'ORE'


def test_trade_monopoly_counts_rival_cities_only():
    game = game_with('TRADE_MONOPOLY')
    hexes = list(game.board.hexes.values())
    mountains = next(h for h in hexes if h.terrain.name == 'MOUNTAINS' and h.number in (6, 8))
    pasture = {v for h in hexes if h.terrain.name == 'PASTURE' for v in h.vertices}
    city = next((v for v in mountains.vertices if v not in pasture), mountains.vertices[0])
    game.board.buildings[city] = Building(1, BuildingKind.CITY)
    forest = next(h for h in hexes if h.terrain.name == 'FOREST')
    game.board.buildings[next(v for v in forest.vertices if v not in mountains.vertices)] = Building(2, BuildingKind.SETTLEMENT)
    ctx = context(game)
    assert rival_production(ctx, 'COIN') >= 5
    best = max(('PAPER', 'CLOTH', 'COIN'), key=lambda c: rival_production(ctx, c))
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'TRADE_MONOPOLY' and action['commodity'] == best == 'COIN'


def test_merchant_goes_on_the_resource_we_hold_most():
    game = game_with('MERCHANT')
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS')
    forest = next(h for h in game.board.hexes.values() if h.terrain.name == 'FOREST')
    game.board.buildings[next(v for v in fields.vertices if v not in forest.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[next(v for v in forest.vertices if v not in fields.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 0, LUMBER=5)
    ctx = context(game)
    on_fields = next(a for a in progress_templates(game) if a['hex'] == fields.id)
    on_forest = next(a for a in progress_templates(game) if a['hex'] == forest.id)
    assert card_score(ctx, on_forest) > card_score(ctx, on_fields)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py -q -k "fleet or monopoly or merchant"`
Expected: the four choice tests FAIL (random material / resource / commodity / equal scores); the rate-two test passes because the base score is already flat.

- [ ] **Step 3: Implement the four bonuses**

In `choice_bonus`, before the final `return 0.0`, add:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py -q`
Expected: all PASS. If `test_resource_monopoly_targets_what_rivals_produce_and_we_need` fails on the `== 10` assertion, the chosen mountains hex is a 6 or 8 (5 pips) touched by one city and one settlement, so 10 is right; check that the fields vertex you placed does not touch the mountains hex (the `not in mountains.vertices` filter guarantees it).

- [ ] **Step 5: Commit**

```bash
git add src/catan_engine/expansion_cards.py tests/test_expansion_cards.py
git commit -m "Expansion Builder: aim Merchant Fleet, the monopolies and the Merchant at real surpluses and needs

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 4: Targeted cards and the follow-up choices

**Files:**
- Modify: `src/catan_engine/expansion_cards.py` (`card_score`, `choice_bonus`, `followup_score`)
- Test: `tests/test_expansion_cards.py`

**Interfaces:**
- Consumes: `context.score(action)` for `move_token`, `improve_city`, `build_city`; `context.view['players'][i]` fields `progress_count`, `score`, `public_hand_count`, `has_longest_route`; `context.view['knights']`, `context.view['routes']`; `context.own`, `context.adj`; `LEVELS`, `CARD_RANK`.
- Produces: `card_score` handling `CRANE` and `MEDICINE` by reuse; `choice_bonus` handling `BISHOP`, `SPY`, `MASTER_MERCHANT`, `DESERTER`, `DIPLOMAT`, `SMITH`; `followup_score` handling the Spy pick (`card`), Commercial Harbor return (`commodity`), Deserter placement (`vertex` + `level`, or `vertex: None`), and the knight given up to a rival's Deserter (`vertex` only).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_expansion_cards.py`:

```python
def test_bishop_prefers_the_hex_where_rivals_produce_and_hold_cards():
    game = game_with('BISHOP')
    rich = next(h for h in game.board.hexes.values() if h.number in (6, 8))
    poor = next(h for h in game.board.hexes.values() if h.number in (2, 12))
    game.board.buildings[rich.vertices[0]] = Building(1, BuildingKind.CITY)
    game.board.buildings[poor.vertices[0]] = Building(2, BuildingKind.SETTLEMENT)
    give(game, 1, ORE=2)
    give(game, 2, ORE=2)
    ctx = context(game)
    on_rich = next(a for a in progress_templates(game) if a['hex'] == rich.id)
    on_poor = next(a for a in progress_templates(game) if a['hex'] == poor.id)
    assert card_score(ctx, on_rich) > card_score(ctx, on_poor)


def test_crane_reuses_the_improvement_score():
    game = game_with('CRANE')
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    game.players[0].improvements['TRADE'] = 2
    give(game, 0, CLOTH=2, PAPER=1, COIN=1)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'CRANE' and action['track'] == 'TRADE'


def test_medicine_beats_paying_full_price_for_the_same_city():
    game = game_with('MEDICINE')
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS')
    game.board.buildings[fields.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 0, ORE=3, GRAIN=2)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action == {'type': 'play_progress', 'card': 'MEDICINE', 'vertex': fields.vertices[0]}


def test_spy_targets_the_fullest_hand_and_takes_the_best_card():
    game = game_with('SPY')
    game.players[1].progress_cards = ['MERCHANT_FLEET', 'ROAD_BUILDING', 'ALCHEMIST']
    game.players[2].progress_cards = ['IRRIGATION']
    bot = scored_cards(5)
    action = bot.choose_action(bot_observation(game, 0))
    assert action == {'type': 'play_progress', 'card': 'SPY', 'player': 1}
    game.act(0, action)
    assert game.phase == 'progress_choice'
    pick = bot.choose_action(bot_observation(game, 0))
    assert pick == {'type': 'progress_choice', 'card': 'ROAD_BUILDING'}


def test_master_merchant_targets_the_largest_richer_hand():
    game = game_with('MASTER_MERCHANT')
    game.players[1].island_points = game.players[2].island_points = 8
    give(game, 1, ORE=6)
    give(game, 2, ORE=2)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action == {'type': 'play_progress', 'card': 'MASTER_MERCHANT', 'player': 1}


def test_deserter_targets_the_strongest_knights():
    game = game_with('DESERTER')
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(1, KnightLevel.MIGHTY, True)
    game.board.knights[v2] = Knight(2, KnightLevel.BASIC, False)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action == {'type': 'play_progress', 'card': 'DESERTER', 'player': 1}


def test_diplomat_removes_a_rival_route_not_its_own():
    game = game_with('DIPLOMAT')
    edges = [e for e in game.board.edges.values() if RouteKind.ROAD in e.allows]
    game.board.routes[edges[0].id] = Route(0, RouteKind.ROAD, built_turn=0)
    game.board.routes[edges[-1].id] = Route(1, RouteKind.ROAD, built_turn=0)
    ctx = context(game)
    own = next(a for a in progress_templates(game) if a['edge'] == edges[0].id)
    rival = next(a for a in progress_templates(game) if a['edge'] == edges[-1].id)
    assert card_score(ctx, rival) > DEFAULT_WEIGHTS['card'] > card_score(ctx, own)


def test_smith_promotes_two_knights_when_it_can():
    game = game_with('SMITH')
    game.players[0].improvements['POLITICS'] = 3
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(0, KnightLevel.BASIC, True)
    game.board.knights[v2] = Knight(0, KnightLevel.BASIC, True)
    action = scored_cards(5).choose_action(bot_observation(game, 0))
    assert action['card'] == 'SMITH' and sorted(action['vertices']) == [v1, v2]


def test_followup_choices_are_ranked():
    game = game_with('SPY')
    give(game, 0, PAPER=3, COIN=1)
    ctx = context(game)
    assert followup_score(ctx, {'type': 'progress_choice', 'card': 'ROAD_BUILDING'}) > followup_score(ctx, {'type': 'progress_choice', 'card': 'INTRIGUE'})
    assert followup_score(ctx, {'type': 'progress_choice', 'commodity': 'PAPER'}) > followup_score(ctx, {'type': 'progress_choice', 'commodity': 'COIN'})
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': None}) < 0
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    ctx = context(game)
    beside, far = ctx.adj[city][0][0], next(v for v in sorted(ctx.adj) if v != city and all(n != city for n, _ in ctx.adj[v]))
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': beside, 'level': 'BASIC'}) > followup_score(ctx, {'type': 'progress_choice', 'vertex': far, 'level': 'BASIC'})
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(0, KnightLevel.MIGHTY, True)
    game.board.knights[v2] = Knight(0, KnightLevel.BASIC, False)
    ctx = context(game)
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': v2}) > followup_score(ctx, {'type': 'progress_choice', 'vertex': v1})


def test_equal_templates_are_still_played():
    game = game_with('ENGINEER')
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    for policy in (flat_cards, scored_cards, timed_cards):
        action = policy(5).choose_action(bot_observation(game, 0))
        assert action == {'type': 'play_progress', 'card': 'ENGINEER', 'vertex': city}


def test_choose_action_leaves_observation_unchanged():
    game = game_with('INVENTOR')
    game.board.buildings[hex_numbered(game, 3).vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    obs = bot_observation(game, 0)
    before = deepcopy(obs)
    timed_cards(5).choose_action(obs)
    assert obs == before
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py -q -k "bishop or crane or medicine or spy or master or deserter or diplomat or smith or followup"`
Expected: FAIL on choices (random target/edge/track) and on `followup_score` ordering (constant 0.1). `test_equal_templates_are_still_played` and `test_choose_action_leaves_observation_unchanged` pass already.

- [ ] **Step 3: Implement**

Replace `card_score` in `src/catan_engine/expansion_cards.py`:

```python
def card_score(context, action):
    """Full Builder score of one ``play_progress`` template."""
    card = action['card']
    if card == 'CRANE':  # a discounted improvement: worth what the improvement is worth, plus the saving
        improve = {key: value for key, value in action.items() if key != 'card'}
        return context.score({**improve, 'type': 'improve_city'}) + 0.5
    if card == 'MEDICINE':  # a discounted city
        return context.score({'type': 'build_city', 'vertex': action['vertex']}) + 0.5
    return context.w['card'] + choice_bonus(context, action)
```

In `choice_bonus`, before the final `return 0.0`, add:

```python
    if card == 'BISHOP':
        h = context.hexes[action['hex']]
        victims = {b['owner'] for x in h['vertices'] if (b := context.buildings.get(x)) and b['owner'] != context.seat
                   and context.view['players'][b['owner']]['public_hand_count'] > 0}
        return context.score({'type': 'move_token', 'hex': action['hex']}) / 5 + 0.3 * len(victims)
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
```

Replace `followup_score`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py tests/test_expansion_mcts_v2.py tests/test_cities_knights_progress.py -q`
Expected: all PASS. If `test_spy_targets_the_fullest_hand_and_takes_the_best_card` fails at `game.act`, the fixture's rivals need a legal Spy target: both rivals hold progress cards, which is the only requirement (`seafarers.py:645`).

- [ ] **Step 5: Commit**

```bash
git add src/catan_engine/expansion_cards.py tests/test_expansion_cards.py
git commit -m "Expansion Builder: target Bishop, Spy, Diplomat, Deserter and the follow-up choices

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 5: Measure rung 1 (scored vs flat) with the experiment framework

**Files:**
- Create: `experiments/specs/ck-cards-4p-scored-vs-flat.json`
- Create: `docs/benchmarks/ck-card-play-2026-10-16.md` (first sections; Task 7 and Task 8 extend it)

**Interfaces:**
- Consumes: the `scored_cards` and `flat_cards` factories, `python -m catan_engine.experiments run`, `scripts/rank_ck_cards.py RUN_DIR --policy NAME`.
- Produces: run directory `work/experiments/ck-cards-scored-vs-flat-20261016` (not committed) and the results note.

- [ ] **Step 1: Write the spec**

Create `experiments/specs/ck-cards-4p-scored-vs-flat.json`:

```json
{
  "name": "ck-cards-4p-scored-vs-flat",
  "question": "Progress-card choice scoring, rung 1 (docs/superpowers/plans/2026-10-15-ck-progress-card-play.md): on fresh 4-player C&K boards, every seat rotation, does the expansion Builder that scores each progress-card template (scored_cards) win more often than the Builder that scores every template equally (flat_cards), and do its Inventor, Alchemist and Merchant Fleet plays realise more value?",
  "primary_metric": "win_rate_excess",
  "rules": {
    "scenario": "base",
    "players": 4,
    "cities_knights": true,
    "target_vp": null,
    "domestic_trade": true,
    "turn_rule": "paired",
    "max_steps": 5000
  },
  "boards": {
    "mode": "random",
    "count": 200,
    "seed": 20261016
  },
  "dice_per_board": 1,
  "lineup": [
    "catan_engine.expansion_builder:scored_cards",
    "catan_engine.expansion_builder:scored_cards",
    "catan_engine.expansion_builder:flat_cards",
    "catan_engine.expansion_builder:flat_cards"
  ],
  "seating": "all_rotations",
  "backend": "python",
  "workers": 8,
  "record": {
    "replays": true,
    "decision_timing": true
  },
  "artifacts": []
}
```

- [ ] **Step 2: Commit the spec so the run is official**

```bash
git add experiments/specs/ck-cards-4p-scored-vs-flat.json
git commit -m "Experiment spec: scored progress-card choices against the flat Builder, 4-player C&K

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

- [ ] **Step 3: Run it (800 games, about 7 minutes on 8 cores)**

```bash
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/ck-cards-4p-scored-vs-flat.json --output work/experiments/ck-cards-scored-vs-flat-20261016
```

Expected: `Tasks: 800 of 800 finished`, integrity line `completed 800, truncated 0, errored 0`, status **official**. If the status says exploratory because `src/` is dirty, the dirt is the other session's untracked files; note that in the results note rather than touching them.

- [ ] **Step 4: Read the report and the per-arm card tables**

```bash
sed -n 1,60p work/experiments/ck-cards-scored-vs-flat-20261016/report.md
PYTHONPATH=src python scripts/rank_ck_cards.py work/experiments/ck-cards-scored-vs-flat-20261016 --policy catan_engine.expansion_builder:scored_cards > work/experiments/ck-cards-scored-vs-flat-20261016/ranking-scored.md
PYTHONPATH=src python scripts/rank_ck_cards.py work/experiments/ck-cards-scored-vs-flat-20261016 --policy catan_engine.expansion_builder:flat_cards > work/experiments/ck-cards-scored-vs-flat-20261016/ranking-flat.md
```

Record from the report: each arm's win rate and excess with its board-bootstrap interval, the head-to-head difference row, and the seat-position row. From the two rankings: the `effect/play` column for INVENTOR, ALCHEMIST, MERCHANT_FLEET, DIPLOMAT, and `benefit/play` for RESOURCE_MONOPOLY, TRADE_MONOPOLY, BISHOP, MASTER_MERCHANT, SPY on each arm.

- [ ] **Step 5: Write the results note**

Create `docs/benchmarks/ck-card-play-2026-10-16.md` following the layout of `docs/benchmarks/ck-card-value-2026-10-15.md` (Status, Question, Setup, Results, What this says, Follow-ups). Fill every number from the files above; do not leave placeholders. The Results section carries two tables:

```markdown
## Results

**Rung 1, scored vs flat** (`work/experiments/ck-cards-scored-vs-flat-20261016`, 800 games):

| arm | seat-games | wins | win rate | excess | board-bootstrap 95% |
|---|---:|---:|---:|---:|---|
| scored_cards | 1600 | … | …% | …pp | [… , …] |
| flat_cards | 1600 | … | …% | …pp | [… , …] |

Head-to-head scored − flat: …pp, 95% [… , …]. Verdict against the pre-registered rule: detected / not detected / worse.

| card | metric | flat | scored | target |
|---|---|---:|---:|---:|
| INVENTOR | pip_delta per play | | | ≥ +1.0 |
| ALCHEMIST | produced per play | | | ≥ 2.5 |
| MERCHANT_FLEET | trades per play | | | ≥ 0.5 |
| DIPLOMAT | opponent routes removed per play | | | ≥ 0.95 |
| RESOURCE_MONOPOLY | benefit per play | | | higher |
| TRADE_MONOPOLY | benefit per play | | | higher |
| BISHOP | benefit per play | | | higher |
| MASTER_MERCHANT | benefit per play | | | higher |
```

(The ellipses and blanks above are what the note must replace with the measured numbers.)

- [ ] **Step 6: Commit the note**

```bash
git add docs/benchmarks/ck-card-play-2026-10-16.md
git commit -m "Benchmark note: scored progress-card choices against the flat Builder (rung 1)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 6: Hold rules (rung 2)

**Files:**
- Modify: `src/catan_engine/expansion_cards.py` (`held`, new `best_route`)
- Test: `tests/test_expansion_cards.py`

**Interfaces:**
- Consumes: `context.knights`, `context.view['barbarian']['distance']`, `context.view['you']['progress_cards']`, `context.connected`, `context.adj`, `context.view['routes']`, `context.route_value(eid)`, `yield_by_total`, `choice_bonus`, `need`, `rivals`, `MAX_HELD`.
- Produces: `held(context, action) -> bool` for `WARLORD`, `RESOURCE_MONOPOLY`, `MERCHANT_FLEET`, `ALCHEMIST`, `ROAD_BUILDING`; `best_route(context) -> float`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_expansion_cards.py`:

```python
def knights_for(game, seat, *states):
    for vertex, (level, active) in zip(sorted(game.board.vertices), states):
        game.board.knights[vertex] = Knight(seat, level, active)


def test_warlord_waits_for_two_inactive_knights():
    game = game_with('WARLORD')
    game.barbarian_distance = 7
    knights_for(game, 0, (KnightLevel.BASIC, False), (KnightLevel.BASIC, True))
    assert timed_cards(5).choose_action(bot_observation(game, 0))['type'] != 'play_progress'
    assert scored_cards(5).choose_action(bot_observation(game, 0))['card'] == 'WARLORD'
    knights_for(game, 0, (KnightLevel.BASIC, False), (KnightLevel.BASIC, False))
    assert timed_cards(5).choose_action(bot_observation(game, 0))['card'] == 'WARLORD'


def test_warlord_plays_one_knight_when_the_barbarians_are_close():
    game = game_with('WARLORD')
    game.barbarian_distance = 1
    knights_for(game, 0, (KnightLevel.BASIC, False))
    assert timed_cards(5).choose_action(bot_observation(game, 0))['card'] == 'WARLORD'


def test_resource_monopoly_waits_for_full_rival_hands_unless_needed():
    game = game_with('RESOURCE_MONOPOLY')
    assert timed_cards(5).choose_action(bot_observation(game, 0))['type'] != 'play_progress'
    give(game, 1, ORE=4, GRAIN=2)
    give(game, 2, ORE=3, GRAIN=3)
    assert timed_cards(5).choose_action(bot_observation(game, 0))['card'] == 'RESOURCE_MONOPOLY'


def test_merchant_fleet_and_alchemist_wait_for_a_use():
    game = game_with('MERCHANT_FLEET')
    assert timed_cards(5).choose_action(bot_observation(game, 0))['type'] != 'play_progress'
    give(game, 0, LUMBER=6)
    assert timed_cards(5).choose_action(bot_observation(game, 0))['card'] == 'MERCHANT_FLEET'
    game = game_with('ALCHEMIST', phase='roll')
    assert timed_cards(5).choose_action(bot_observation(game, 0))['type'] == 'roll'
    game.board.buildings[hex_numbered(game, 3).vertices[0]] = Building(0, BuildingKind.CITY)
    assert sum(timed_cards(5).choose_action(bot_observation(game, 0))['dice']) == 3


def test_road_building_waits_for_a_worthwhile_edge():
    game = game_with('ROAD_BUILDING')
    ctx = context(game)
    assert ctx.connected == set() and held(ctx, {'type': 'play_progress', 'card': 'ROAD_BUILDING'})
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    assert timed_cards(5).choose_action(bot_observation(game, 0))['card'] == 'ROAD_BUILDING'


def test_hand_limit_overrides_hold():
    game = game_with('WARLORD', 'MERCHANT_FLEET', 'RESOURCE_MONOPOLY', 'ALCHEMIST')
    game.barbarian_distance = 7
    knights_for(game, 0, (KnightLevel.BASIC, False))
    assert timed_cards(5).choose_action(bot_observation(game, 0))['type'] == 'play_progress'
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py -q -k "waits or close or hand_limit"`
Expected: the `waits` tests FAIL (the timed arm plays immediately); `test_warlord_plays_one_knight_when_the_barbarians_are_close` and `test_hand_limit_overrides_hold` pass already.

- [ ] **Step 3: Implement the hold rules**

Replace `held` in `src/catan_engine/expansion_cards.py` and add `best_route` above it:

```python
def best_route(context):
    """Best route value among empty edges touching the Builder's network (what Road Building would place)."""
    routes = context.view['routes']
    candidates = {eid for x in context.connected for _, eid in context.adj[x] if eid not in routes}
    return max((context.route_value(eid) for eid in candidates), default=-0.5)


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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=src python -m pytest tests/test_expansion_cards.py tests/test_expansion_builder.py tests/test_expansion_mcts_v2.py tests/test_cities_knights_progress.py -q`
Expected: all PASS. `test_complete_expansion_games` still reaches `play_progress` in C&K games (held cards are played by the hand limit or when conditions arrive).

- [ ] **Step 5: Commit**

```bash
git add src/catan_engine/expansion_cards.py tests/test_expansion_cards.py
git commit -m "Expansion Builder: hold Warlord, Resource Monopoly, Merchant Fleet, Alchemist and Road Building for a use

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 7: Measure rung 2 (timed vs scored)

**Files:**
- Create: `experiments/specs/ck-cards-4p-timed-vs-scored.json`
- Modify: `docs/benchmarks/ck-card-play-2026-10-16.md` (add the rung 2 table and verdict)

**Interfaces:**
- Consumes: `timed_cards`, `scored_cards`; same tooling as Task 5.
- Produces: run directory `work/experiments/ck-cards-timed-vs-scored-20261016`.

- [ ] **Step 1: Write the spec**

Create `experiments/specs/ck-cards-4p-timed-vs-scored.json`, identical to `experiments/specs/ck-cards-4p-scored-vs-flat.json` except:

```json
  "name": "ck-cards-4p-timed-vs-scored",
  "question": "Progress-card timing, rung 2 (docs/superpowers/plans/2026-10-15-ck-progress-card-play.md): on the same 200 fresh 4-player C&K boards as rung 1, every seat rotation, does holding Warlord, Resource Monopoly, Merchant Fleet, Alchemist and Road Building for a use (timed_cards) win more often than playing scored choices immediately (scored_cards)?",
  "lineup": [
    "catan_engine.expansion_builder:timed_cards",
    "catan_engine.expansion_builder:timed_cards",
    "catan_engine.expansion_builder:scored_cards",
    "catan_engine.expansion_builder:scored_cards"
  ],
```

(`boards.seed` stays 20261016 so both rungs use the same boards.)

- [ ] **Step 2: Commit the spec, run, rank**

```bash
git add experiments/specs/ck-cards-4p-timed-vs-scored.json
git commit -m "Experiment spec: timed progress-card play against scored choices, 4-player C&K

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/ck-cards-4p-timed-vs-scored.json --output work/experiments/ck-cards-timed-vs-scored-20261016
sed -n 1,60p work/experiments/ck-cards-timed-vs-scored-20261016/report.md
PYTHONPATH=src python scripts/rank_ck_cards.py work/experiments/ck-cards-timed-vs-scored-20261016 --policy catan_engine.expansion_builder:timed_cards > work/experiments/ck-cards-timed-vs-scored-20261016/ranking-timed.md
PYTHONPATH=src python scripts/rank_ck_cards.py work/experiments/ck-cards-timed-vs-scored-20261016 --policy catan_engine.expansion_builder:scored_cards > work/experiments/ck-cards-timed-vs-scored-20261016/ranking-scored.md
```

Expected: 800 of 800 finished, 0 errored.

- [ ] **Step 3: Extend the results note**

Add to `docs/benchmarks/ck-card-play-2026-10-16.md` under Results a **Rung 2, timed vs scored** table with the same columns as rung 1, the head-to-head row, the verdict under the pre-registered rule, and a short per-card table for WARLORD (benefit per play, plays per seat), RESOURCE_MONOPOLY (benefit per play), MERCHANT_FLEET (trades per play), ALCHEMIST (produced per play), ROAD_BUILDING (benefit per play) on each arm. Also report `progress_discarded` if the box score exposes it in the seat rows (`stats["seats"][i]`), since holding cards can raise forced discards.

- [ ] **Step 4: Apply the promotion rule**

Per the Global Constraints: if `timed` is not worse than `scored`, the default stays `timed` (no code change). Otherwise set `card_policy='timed'` to `'scored'` in `ExpansionBuilder.__init__` and in `_Context.__init__`, update `test_card_policy_values_and_factories` (`ExpansionBuilder(1).card_policy == 'scored'`), rerun the tests and commit with the message `Expansion Builder: keep scored choices as the default; timing did not help (see ck-card-play note)`. If `scored` was itself worse than `flat` in Task 5, the default becomes `'flat'` the same way.

- [ ] **Step 5: Commit the note**

```bash
git add docs/benchmarks/ck-card-play-2026-10-16.md
git commit -m "Benchmark note: timed progress-card play against scored choices (rung 2)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 8: Rerun the card-value spec for both bots, document, record the policy change

**Files:**
- Modify: `docs/benchmarks/ck-card-play-2026-10-16.md` (final section), `docs/benchmarks/ck-card-value-2026-10-15.md` (Follow-ups: link the new note), `docs/BUILDER.md:55-56`, `docs/POLICIES.md` changelog

**Interfaces:**
- Consumes: `experiments/specs/ck-card-value-4p-builder-vs-mcts.json` unchanged (its default `ExpansionBuilder` and `SearchPolicy` now carry the promoted card policy), `scripts/rank_ck_cards.py`.
- Produces: run directory `work/experiments/ck-card-value-20261016` and the ranking `docs/benchmarks/ck-card-play-2026-10-16-ranking.md`.

- [ ] **Step 1: Rerun the existing spec into a new directory**

```bash
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/ck-card-value-4p-builder-vs-mcts.json --output work/experiments/ck-card-value-20261016
PYTHONPATH=src python scripts/rank_ck_cards.py work/experiments/ck-card-value-20261016 > docs/benchmarks/ck-card-play-2026-10-16-ranking.md
sed -n 1,40p work/experiments/ck-card-value-20261016/report.md
```

Expected: 480 of 480 finished. The report's Lineup line shows new `policy_hash` values for both `ExpansionBuilder` and `SearchPolicy` (the 2026-10-15 run had `7ad5dcce3a47` and `649fd4f1efb3`); the Behaviour line gives the new behaviour hashes on bank `base4p-ck-v1-24a84c99`.

- [ ] **Step 2: Finish the results note**

Add a section **Both bots after the change** to `docs/benchmarks/ck-card-play-2026-10-16.md`: the Builder and MCTS win rates (the 2026-10-15 run had 24.0% and 26.0%), and a table of the same card metrics as Task 5 with columns `2026-10-15` (from `docs/benchmarks/ck-card-value-2026-10-15-ranking.md`) and `2026-10-16` (from the new ranking). State plainly what moved and what did not. Then append a "What this says" paragraph and the "Follow-ups" list; carry over the still-open items from the 15 October note (knight movement and robber chasing, counterfactual card value).

- [ ] **Step 3: Update the standing docs**

In `docs/benchmarks/ck-card-value-2026-10-15.md`, under Follow-ups, replace the Merchant Fleet / Inventor bullet with: `Done 16 October 2026: see ck-card-play-2026-10-16.md.`

In `docs/BUILDER.md`, replace the sentence `Progress-card effects currently share a coarse preference; ship repositioning and detailed card combinations remain limitations.` with:

```markdown
Progress-card templates are scored by `src/catan_engine/expansion_cards.py`
(public information only: Alchemist dice and Inventor swaps by production,
Merchant Fleet and the monopolies by surplus and need, Bishop by the robber
score, targeted cards by the target's public state) and some cards are held
until they have a use; `card_policy` selects `flat` (the 2026-10-05
behaviour), `scored` or `timed` (default), see
docs/benchmarks/ck-card-play-2026-10-16.md. Ship repositioning and detailed
card combinations remain limitations.
```

In `docs/POLICIES.md`, add a changelog row (the policy and behaviour hashes come from the Step 1 report's Lineup and Behaviour lines; the base3p/base4p bank columns do not apply to a C&K policy, so write the C&K bank id and hash in the behaviour column):

```markdown
| 2026-10-16 | `catan_engine.expansion_builder:ExpansionBuilder` | - | `<policy_hash from report>` | `<behavior_hash>` on `base4p-ck-v1-24a84c99` | Progress-card templates scored and timed (`card_policy='timed'`); before: random choice among a card's templates, hash `7ad5dcce3a47` / `ee3f463d336e` | docs/benchmarks/ck-card-play-2026-10-16.md |
| 2026-10-16 | `catan_engine.expansion_mcts:SearchPolicy` | - | `<policy_hash from report>` | `<behavior_hash>` on `base4p-ck-v1-24a84c99` | Inherits the Builder's card policy; before `649fd4f1efb3` / `c0b856881f25` | docs/benchmarks/ck-card-play-2026-10-16.md |
```

- [ ] **Step 4: Run the full test suite once**

Run: `PYTHONPATH=src python -m pytest -q -x`
Expected: PASS. If an unrelated test from the other session's untracked files fails, say so in the final report and do not fix it here.

- [ ] **Step 5: Commit**

```bash
git add docs/benchmarks/ck-card-play-2026-10-16.md docs/benchmarks/ck-card-play-2026-10-16-ranking.md docs/benchmarks/ck-card-value-2026-10-15.md docs/BUILDER.md docs/POLICIES.md
git commit -m "C&K progress-card play: rerun card-value spec for both bots, docs and policy changelog

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

Leave the branch unmerged; the merge into `main` is the user's call (another session holds uncommitted work in the tree).

---

## Self-review notes

- Coverage: every card with a choice in the diagnosis table has a scoring rule (Tasks 2-4) and a test; every hold rule (Task 6) has a test; the three measurements (rung 1, rung 2, both bots) are Tasks 5, 7, 8; docs and the policy changelog are Task 8. Engineer, Irrigation, Mining, Wedding, Saboteur, Commercial Harbor, Constitution, Printer, Intrigue, Warlord keep the flat base score on purpose (no choice to make, or the choice is the engine's count template the Builder already fills).
- Names used across tasks: `card_score`, `choice_bonus`, `followup_score`, `held`, `best_route`, `yield_by_total`, `pip_delta`, `need`, `surplus`, `rival_production`, `rival_mean`, `rivals`, `cards_per_roll`, `pips`, `LEVELS`, `CARD_RANK`, `CARD_POLICIES`, `MAX_HELD`; `_Context(obs, weights, card_policy='timed')` with `templates` and `rates`; factories `flat_cards`, `scored_cards`, `timed_cards`.
- Sample size: 800 games per paired run gives a head-to-head interval of roughly ±3.5 points; a real gain smaller than that reads as "not detected", which the note must say rather than round up.
