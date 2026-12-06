"""Select the Base policy or the bundled, versioned expansion checkpoint."""
from pathlib import Path

from .builder import BuildPolicy
from .expansion_builder import ExpansionBuilder

# Builder-family kinds that play Base games only (no expansions).
BASE_ONLY_KINDS = ('builder-tuned', 'builder-classic')
# Seafarers-only maps whose room Builder uses the learned setup (not Greater Catan: unmeasured).
SEAFARERS_LEARNED_SETUP_MAPS = ('new-shores', 'four-islands', 'fog-islands', 'oceania', 'through-the-desert')
# Seafarers-only maps whose room Builder counts islands as printed scoring regions (not Greater Catan:
# its regions depend on the seed).
ISLAND_REGION_MAPS = ('new-shores', 'four-islands', 'fog-islands', 'oceania', 'through-the-desert')


def playable_builder(scenario, expansions, seed, *, learned_setup=True):
    """The room Builder. ``learned_setup=False`` returns the Builder without the learned setup wrapper (Base + C&K:
    the Aqueduct-only checkpoint; Seafarers: the plain room Builder; the initial_placement control arms)."""
    if scenario == 'base' and not expansions:
        # Tuned weights plus port-aware planning: +5.2 pp (4p) and +7.5 pp (3p) over the
        # tuned Builder (docs/benchmarks/port-value-2026-10-17.md). Plain BuildPolicy is
        # still selectable as 'builder-classic'.
        from .builder_params import port_route_tuned
        return port_route_tuned(seed)
    mode = ('cities_knights' if scenario == 'base' else 'combined') if 'cities_knights' in expansions else 'seafarers'
    # Seafarers-only rooms use marginal route scoring (docs/benchmarks/seafarers-routes-2026-10-17.md) and
    # value fog exploration: +7.0 pp [+4.6, +9.4] pooled on Fog Islands + Oceania, identical play on maps
    # without fog (docs/benchmarks/seafarers-explore-2026-11-24.md). C&K modes keep greedy routes until measured.
    from .expansion_builder import EXPLORE_WEIGHT
    options = dict(route_policy='marginal', explore_weight=EXPLORE_WEIGHT) if mode == 'seafarers' else {}
    if mode == 'cities_knights':
        # Base + C&K rooms pick the Aqueduct resource that best advances the purchase targets: +4.0 pp
        # [+1.2, +6.8] over 600 games (docs/benchmarks/ck-leaks-2026-11-25.md). Combined rooms: unmeasured.
        options = dict(choice_policy='aqueduct')
    if mode == 'combined':
        # Combined (Seafarers + C&K) rooms: marginal routes + fog exploration + Aqueduct need-pick + the
        # 'combined-builder-random' learned setup (combined_all_fixes): +17.8 pp [+14.6, +20.8] pooled over
        # New Shores, Four Islands and Fog Islands at 4 players (docs/benchmarks/combined-room-2026-12-02.md).
        # ``learned_setup=False`` keeps the options but drops the setup wrapper (combined_seafixes_aqueduct).
        return combined_all_fixes(seed) if learned_setup else combined_seafixes_aqueduct(seed)
    if mode == 'seafarers' and scenario in ISLAND_REGION_MAPS:
        # Islands = the engine's printed scoring regions (island_regions='scenario'): +3.9 pp [+2.8, +4.9] excess
        # on Through the Desert, identical decisions on the other four maps (docs/benchmarks/td-islands-2026-12-01.md).
        options['island_regions'] = 'scenario'
    if learned_setup and mode == 'cities_knights':
        # Base + C&K rooms (3-4 players; 5-6 player rooms get no Builder): the full C&K stack, i.e. need-aware
        # 7-discards, lowest-production city loss, lowest-ranked progress discard, hand_risk 1.0, knights chase the
        # robber, Monopoly targets from known holdings, plus the learned setup. +5.2 pp [+3.9, +6.5] at 4 players,
        # +8.5 pp at 3 players vs the previous room Builder (docs/benchmarks/ck-full-stack-2026-12-02.md).
        # ``learned_setup=False`` still returns the unwrapped Aqueduct-only checkpoint (initial_placement control).
        return ck_room_builder_full(seed)
    # (The C&K learned setup, 'ck-builder' weights: +8.7 pp, docs/benchmarks/initial-placement-learned-setup-2026-10-18.md.)
    builder = ExpansionBuilder.load(Path(__file__).with_name('models') / f'builder-{mode}.json', seed, **options)
    if learned_setup and mode == 'seafarers' and scenario in SEAFARERS_LEARNED_SETUP_MAPS:
        # Seafarers-only rooms pick setup settlements with the 'seafarers-builder-random' weights; setup routes and
        # every later decision are the room Builder's. +15.2 pp [+12.5, +17.9] pooled over NS/FI/TD/OC/Fog, Fog
        # +4.7 pp (docs/benchmarks/seafarers-room-setup-2026-12-02.md; measured with land islands).
        from .initial_placement_learned import LearnedSetup
        return LearnedSetup(builder, seed, 'seafarers-builder-random', mode='seafarers')
    return builder


def playable_bot(kind, scenario, expansions, seed):
    """A playable Builder-family policy: ``builder``, or (Base only) ``builder-tuned`` / ``builder-classic``."""
    if kind in BASE_ONLY_KINDS:
        if scenario != 'base' or expansions:
            raise ValueError(f'the {"tuned" if kind == "builder-tuned" else "classic"} Builder plays Base games only')
        if kind == 'builder-classic':
            return BuildPolicy(seed)
        from .builder_params import tuned_fixed
        return tuned_fixed(seed)
    if kind == 'lookahead':
        # Seafarers rollout search with a 2 s cap per searched decision, islands as printed scoring regions, and
        # the learned 'seafarers-builder-random' setup: +15.0 pp [+11.8, +18.1] pooled over the five maps
        # (docs/benchmarks/lookahead-setup-2026-12-02.md). Fog Islands was null (+1.4 pp [-5.0, +7.3]), so it
        # keeps the look-ahead's own setup there.
        from .seafarers_search import seafarers_search_capped_islands, seafarers_search_learned_setup
        if scenario == 'fog-islands':
            return seafarers_search_capped_islands(seed)
        return seafarers_search_learned_setup(seed)
    if kind in ('carbon', 'carbon-trader'):
        from .carbon_policies import playable_carbon
        return playable_carbon(scenario, expansions, seed, trading=(kind == 'carbon-trader'))
    if kind != 'builder':
        raise ValueError(f'unknown Builder kind {kind!r}')
    return playable_builder(scenario, expansions, seed)


def playable_mcts(scenario, expansions, seed, *, learned_setup=True):
    """The room MCTS. Base + C&K rooms pick setup settlements with the fitted 'ck-builder' weights (+12.8 pp
    [+7.5, +17.8] over plain MCTS, docs/benchmarks/ck-search-2026-10-19.md on branch ck-search); every later
    decision is SearchPolicy's. ``learned_setup=False`` returns plain SearchPolicy."""
    from .expansion_mcts import SearchPolicy
    policy = SearchPolicy(seed)
    if learned_setup and scenario == 'base' and list(expansions) == ['cities_knights']:
        from .initial_placement_learned import LearnedSetup
        return LearnedSetup(policy, seed, 'ck-builder', mode='ck')
    return policy


def ck_room_builder(seed):
    """Experiment control, frozen: the Base + C&K room Builder before ck_room_builder_full became the room default
    (learned setup + checkpoint Builder with the Aqueduct need-pick)."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct')


def ck_room_mcts(seed):
    """Experiment factory: the Base + C&K room MCTS (learned setup + SearchPolicy)."""
    return playable_mcts('base', ['cities_knights'], seed)


def _ck_room_builder_options(seed, **options):
    """The Base + C&K room Builder (learned setup) with ExpansionBuilder ``options`` on the checkpoint."""
    from .initial_placement_learned import LearnedSetup
    builder = ExpansionBuilder.load(Path(__file__).with_name('models') / 'builder-cities_knights.json', seed, **options)
    return LearnedSetup(builder, seed, 'ck-builder', mode='ck')


def ck_room_builder_threat(seed):
    """Experiment arm (docs/benchmarks/ck-leaks-2026-11-25.md): the room Builder with barbarian-aware knight
    effort (defense_policy='threat', threat_distance 3). Not the room default."""
    return _ck_room_builder_options(seed, defense_policy='threat')


def ck_room_builder_threat2(seed):
    """Pilot setting: threat_distance 2."""
    return _ck_room_builder_options(seed, defense_policy='threat', threat_distance=2)


def ck_room_builder_threat4(seed):
    """Pilot setting: threat_distance 4."""
    return _ck_room_builder_options(seed, defense_policy='threat', threat_distance=4)



def ck_room_builder_need(seed):
    """Experiment arm (docs/benchmarks/ck-leaks-2026-11-25.md): the room Builder whose Aqueduct picks and forced
    discards follow its purchase targets (choice_policy='need'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='need')


def ck_room_builder_aqueduct(seed):
    """Pilot setting: only the Aqueduct pick follows the targets."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct')


def ck_room_builder_discard(seed):
    """Pilot setting: only forced discards follow the targets."""
    return _ck_room_builder_options(seed, choice_policy='discard')


def ck_room_mcts_need(seed):
    """Experiment arm: the room MCTS with choice_policy='need' for the decisions it defers to the Builder
    (Aqueduct picks and forced discards are never searched). Not the room default."""
    policy = playable_mcts('base', ['cities_knights'], seed)
    policy.policy.choice_policy = 'need'
    return policy


def ck_room_mcts_aqueduct(seed):
    """Experiment arm: the room MCTS with choice_policy='aqueduct' for the Aqueduct picks it defers to the
    Builder (they are never searched). Not the room default."""
    policy = playable_mcts('base', ['cities_knights'], seed)
    policy.policy.choice_policy = 'aqueduct'
    return policy


# ----- combined (Seafarers + C&K) room arms: docs/benchmarks/combined-room-2026-12-02.md -----

def _combined_builder(seed, **options):
    return ExpansionBuilder.load(Path(__file__).with_name('models') / 'builder-combined.json', seed, **options)


def combined_room_control(seed):
    """Experiment control: the pre-2026-12-02 combined room Builder (checkpoint, no options, no learned setup)."""
    return _combined_builder(seed)


def combined_seafarers_fixes(seed):
    """Experiment arm: the combined checkpoint with the Seafarers room fixes (marginal routes + fog exploration)."""
    from .expansion_builder import EXPLORE_WEIGHT
    return _combined_builder(seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT)


def combined_all_fixes(seed):
    """Experiment arm: combined_seafarers_fixes plus the C&K Aqueduct need-pick and the learned setup fitted on
    random New Shores combined boards (weights 'combined-builder-random')."""
    from .expansion_builder import EXPLORE_WEIGHT
    from .initial_placement_learned import LearnedSetup
    builder = _combined_builder(seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT, choice_policy='aqueduct')
    return LearnedSetup(builder, seed, 'combined-builder-random', mode='combined')


COMBINED_CK_STACK_OPTIONS = dict(choice_policy='need', city_loss_policy='production', progress_discard_policy='rank',
                                 hand_risk=1.0, knight_policy='chase', monopoly_policy='holdings')


def combined_all_fixes_ckstack(seed):
    """Experiment arm (docs/benchmarks/combined-ck-stack-2026-12-02.md): combined_all_fixes plus the C&K options of
    ck_room_builder_full (need-aware 7-discards with the Aqueduct need-pick, lowest-production city loss,
    lowest-ranked progress discard, hand_risk 1.0, knight_policy='chase', monopoly_policy='holdings'). Not the room
    default."""
    from .expansion_builder import EXPLORE_WEIGHT
    from .initial_placement_learned import LearnedSetup
    builder = _combined_builder(seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT, **COMBINED_CK_STACK_OPTIONS)
    return LearnedSetup(builder, seed, 'combined-builder-random', mode='combined')


def combined_setup_only(seed):
    """Ablation arm: the combined room checkpoint (no options) with the 'combined-builder-random' learned setup."""
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(_combined_builder(seed), seed, 'combined-builder-random', mode='combined')


def combined_seafixes_aqueduct(seed):
    """Ablation arm: combined_all_fixes without the learned setup (marginal routes + exploration + Aqueduct pick)."""
    from .expansion_builder import EXPLORE_WEIGHT
    return _combined_builder(seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT, choice_policy='aqueduct')


# Mandatory-choice arms (docs/benchmarks/ck-choices-2026-11-30.md). Each is the C&K room Builder
# (learned setup, choice_policy='aqueduct') plus the named options; none is the room default.
def ck_room_builder_discardneed(seed):
    """Room Builder + need-aware 7-discards (choice_policy='need' = Aqueduct + discard)."""
    return _ck_room_builder_options(seed, choice_policy='need')


def ck_room_builder_cityloss(seed):
    """Room Builder + barbarian city loss takes the lowest-production city (city_loss_policy='production')."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', city_loss_policy='production')


def ck_room_builder_progdiscard(seed):
    """Room Builder + progress-card limit drops the lowest-ranked card (progress_discard_policy='rank')."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', progress_discard_policy='rank')


def ck_room_builder_hedge05(seed):
    """Room Builder + discard-risk credit for spending, hand_risk 0.5."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', hand_risk=0.5)


def ck_room_builder_hedge1(seed):
    """Room Builder + discard-risk credit for spending, hand_risk 1.0."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', hand_risk=1.0)


def ck_room_builder_choices(seed, **overrides):
    """The pre-registered combined arm (docs/benchmarks/ck-choices-2026-11-30.md): need-aware 7-discards (with the
    room's Aqueduct need-pick), lowest-production city loss, lowest-ranked progress discard. ``overrides`` give the
    leave-one-out and hedge arms."""
    options = dict(choice_policy='need', city_loss_policy='production', progress_discard_policy='rank')
    options.update(overrides)
    return _ck_room_builder_options(seed, **options)


def ck_room_builder_choices_hedge(seed):
    """Secondary arm: the combined arm plus the discard-risk spending credit (hand_risk 1.0)."""
    return ck_room_builder_choices(seed, hand_risk=1.0)


def ck_room_builder_choices_no_discard(seed):
    """Leave-one-out: the combined arm with legacy 7-discards (Aqueduct need-pick kept)."""
    return ck_room_builder_choices(seed, choice_policy='aqueduct')


def ck_room_builder_choices_no_cityloss(seed):
    """Leave-one-out: the combined arm with the legacy (random) city loss."""
    return ck_room_builder_choices(seed, city_loss_policy='legacy')


def ck_room_builder_choices_no_progdiscard(seed):
    """Leave-one-out: the combined arm with the legacy (random) progress discard."""
    return ck_room_builder_choices(seed, progress_discard_policy='legacy')


def ck_room_builder_chase(seed):
    """Experiment arm (docs/benchmarks/ck-knights-2026-11-30.md): the room Builder (learned setup, Aqueduct
    need-pick) whose active knights chase the robber off its production (knight_policy='chase'). Not the room
    default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', knight_policy='chase')


def ck_room_builder_chase_activate(seed):
    """Experiment arm: ck_room_builder_chase plus activating a knight next to a blocking robber
    (knight_policy='chase_activate'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', knight_policy='chase_activate')


def ck_room_builder_chase_safe(seed):
    """Experiment arm: ck_room_builder_chase that never chases when the knight's strength cannot be restored
    near an attack (knight_policy='chase_safe'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', knight_policy='chase_safe')


def ck_room_builder_chase_any(seed):
    """Experiment arm: knights chase the robber wherever it stands when the gain beats the cost
    (knight_policy='chase_any'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', knight_policy='chase_any')


def ck_room_builder_chase_safe2(seed):
    """Experiment arm: ck_room_builder_chase_safe that reactivates the chasing knight first when an attack is
    near (knight_policy='chase_safe2', the grain is reserved). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', knight_policy='chase_safe2')


def ck_room_builder_stack(seed):
    """Stacking arm (docs/benchmarks/ck-choices-2026-11-30.md): ck_room_builder_choices_hedge plus knights that chase
    the robber (knight_policy='chase', docs/benchmarks/ck-knights-2026-11-30.md). Not the room default."""
    return ck_room_builder_choices(seed, hand_risk=1.0, knight_policy='chase')


def ck_room_builder_monopoly(seed):
    """Experiment arm (docs/benchmarks/ck-progress-rule-2026-12-02.md): the room Builder (learned setup, Aqueduct
    need-picks) whose Resource/Trade Monopoly targets value an upper bound of what the card takes from rivals' known
    holdings (monopoly_policy='holdings'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', monopoly_policy='holdings')


def ck_room_builder_monopoly_expected(seed):
    """Follow-up arm (same note): as ck_room_builder_monopoly, but the take is an estimate over how the rivals'
    known holdings are split between them (monopoly_policy='expected'). Not the room default."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct', monopoly_policy='expected')


def ck_room_builder_aqueduct_only(seed):
    """Control check: _ck_room_builder_options with the room's options only; plays exactly as ck_room_builder."""
    return _ck_room_builder_options(seed, choice_policy='aqueduct')


def ck_room_builder_full(seed):
    """Full-stack arm (docs/benchmarks/ck-full-stack-2026-12-02.md): ck_room_builder_stack (need-aware 7-discards with
    the room's Aqueduct need-pick, lowest-production city loss, lowest-ranked progress discard, hand_risk 1.0,
    knight_policy='chase') plus monopoly_policy='holdings' (ck_room_builder_monopoly). Not the room default."""
    return ck_room_builder_choices(seed, hand_risk=1.0, knight_policy='chase', monopoly_policy='holdings')


def seafarers_room_control(seed):
    """Experiment control, frozen: the Seafarers-only room Builder as measured in seafarers-room-setup (marginal
    routes + fog exploration, land islands, plain Builder setup). Scenario-independent for Seafarers-only maps.
    (Frozen on integration-20261202: the room Builder has since gained island_regions='scenario'.)"""
    from .expansion_builder import EXPLORE_WEIGHT, SEAFARERS_MODEL
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT)


def seafarers_room_learned_setup(seed):
    """Experiment factory: ``seafarers_room_control`` with setup settlements chosen by ``LearnedSetup``
    (weights 'seafarers-builder-random', fitted on random New Shores boards); setup routes and every later
    decision are the room Builder's (docs/benchmarks/seafarers-room-setup-2026-12-02.md, branch seafarers-room-setup)."""
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(seafarers_room_control(seed), seed, 'seafarers-builder-random', mode='seafarers')
