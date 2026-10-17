"""Select the Base policy or the bundled, versioned expansion checkpoint."""
from pathlib import Path

from .builder import BuildPolicy
from .expansion_builder import ExpansionBuilder


def playable_builder(scenario, expansions, seed):
    if scenario == 'base' and not expansions:
        return BuildPolicy(seed)
    mode = ('cities_knights' if scenario == 'base' else 'combined') if 'cities_knights' in expansions else 'seafarers'
    # Seafarers-only rooms use marginal route scoring (docs/benchmarks/seafarers-routes-2026-10-17.md);
    # C&K modes keep greedy routes until measured.
    options = dict(route_policy='marginal') if mode == 'seafarers' else {}
    return ExpansionBuilder.load(Path(__file__).with_name('models') / f'builder-{mode}.json', seed, **options)


def playable_bot(kind, scenario, expansions, seed):
    """A playable Builder-family policy: ``builder`` or ``builder-tuned`` (Base only)."""
    if kind == 'builder-tuned':
        if scenario != 'base' or expansions:
            raise ValueError('the tuned Builder plays Base games only')
        from .builder_params import tuned_fixed
        return tuned_fixed(seed)
    if kind != 'builder':
        raise ValueError(f'unknown Builder kind {kind!r}')
    return playable_builder(scenario, expansions, seed)
