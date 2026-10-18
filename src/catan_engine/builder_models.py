"""Select the Base policy or the bundled, versioned expansion checkpoint."""
from pathlib import Path

from .builder import BuildPolicy
from .expansion_builder import ExpansionBuilder

# Builder-family kinds that play Base games only (no expansions).
BASE_ONLY_KINDS = ('builder-tuned', 'builder-classic')


def playable_builder(scenario, expansions, seed):
    if scenario == 'base' and not expansions:
        # Tuned weights plus port-aware planning: +5.2 pp (4p) and +7.5 pp (3p) over the
        # tuned Builder (docs/benchmarks/port-value-2026-10-17.md). Plain BuildPolicy is
        # still selectable as 'builder-classic'.
        from .builder_params import port_route_tuned
        return port_route_tuned(seed)
    mode = ('cities_knights' if scenario == 'base' else 'combined') if 'cities_knights' in expansions else 'seafarers'
    # Seafarers-only rooms use marginal route scoring (docs/benchmarks/seafarers-routes-2026-10-17.md);
    # C&K modes keep greedy routes until measured.
    options = dict(route_policy='marginal') if mode == 'seafarers' else {}
    return ExpansionBuilder.load(Path(__file__).with_name('models') / f'builder-{mode}.json', seed, **options)


def playable_bot(kind, scenario, expansions, seed):
    """A playable Builder-family policy: ``builder``, or (Base only) ``builder-tuned`` / ``builder-classic``."""
    if kind in BASE_ONLY_KINDS:
        if scenario != 'base' or expansions:
            raise ValueError(f'the {"tuned" if kind == "builder-tuned" else "classic"} Builder plays Base games only')
        if kind == 'builder-classic':
            return BuildPolicy(seed)
        from .builder_params import tuned_fixed
        return tuned_fixed(seed)
    if kind != 'builder':
        raise ValueError(f'unknown Builder kind {kind!r}')
    return playable_builder(scenario, expansions, seed)
