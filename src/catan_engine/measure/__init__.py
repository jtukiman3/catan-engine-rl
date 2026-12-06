"""Measurement for any experiments-framework run: fewer games for the same confidence.

    PYTHONPATH=src python -m catan_engine.measure estimate RUN --treatment-point setup|play|turn:N|board
                       [--policy P] [--covariates auto|none|LIST] [--metric win vp] [--versus Q]
                       [--paired RUN_B --policy-b Q] [--out DIR]
    PYTHONPATH=src python -m catan_engine.measure power RUN --treatment-point P --effect 0.02 [0.03 ...]
    PYTHONPATH=src python -m catan_engine.measure maps RUN [RUN ...] [--policy P] [--axes K]
    PYTHONPATH=src python -m catan_engine.measure decouple RUN [RUN ...] [--factor-map SPEC] [--luck]
                       [--draws 2000] [--out DIR]   (see ``decouple``: policy / seat / board decomposition)
    PYTHONPATH=src python -m catan_engine.measure setup-anatomy RUN_OR_CSV [...] [--factor-map SPEC] [--out DIR]
                       (see ``setup_anatomy``: polar opening blocks, OOF Shapley, bottleneck, KHB, dot equivalents)

``--covariates`` may add ONE zero-mean martingale family, legal at every point: ``luck`` or ``state_luck``
(``:pls`` default, ``:ridge``), see ``martingale``; ``mlmc`` is the early-truncation estimator.

``estimate`` reports, per policy, the naive and the covariate-adjusted win-rate excess (and mean final
VP with ``--metric vp``), both with board-bootstrap CIs, the variance-reduction factor and the
equivalent number of naive games, plus a balance check. Covariates must be pre-treatment: the user
declares where the arms first differ and anything measured later is refused (``points``). Adjustment
is a cross-fitted control variate (``estimate``): unbiased whatever the covariate model, useful in
proportion to how much outcome variance the model explains. ``power`` turns a pilot run into games
needed, naive vs adjusted. ``maps`` finds readable board axes and where an effect varies along them.

Reuses ``catan_engine.compression``: ``extract`` (verified replay re-walk and its cache, here at fixed
rounds), ``fit`` (board folds, ridge models, board bootstrap), ``interpret.STABLE`` and ``report``
(NaN-safe JSON). Writes ``MEASURE.md`` + ``measure.json`` (``POWER.md`` / ``MAPS.md`` for the others).
Design: docs/superpowers/specs/2026-12-03-measurement-module-design.md.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

MEASURE_VERSION = 1


def estimate(directory: str | Path, *, treatment_point: str, policy: str | None = None,
             covariates: str | list[str] | None = "auto", metrics: tuple[str, ...] = ("win",),
             versus: str | None = None, paired: str | Path | None = None, policy_b: str | None = None,
             by_point: bool = True, effects: tuple[float, ...] | None = None, out: str | Path | None = None,
             draws: int | None = None, seed: int | None = None, cache=None, workers: int | None = None,
             log=None, write: bool = True) -> dict[str, Any]:
    """Naive vs adjusted estimates for a run (see the package docstring). Raises ``LeakageError``."""
    from . import adjust as E
    from . import points as P
    from . import report
    started = time.time()
    point = P.parse_point(treatment_point)
    chosen = P.resolve(point, covariates)
    draws = draws or E.DRAWS
    seed = E.SEED if seed is None else seed
    # one load with the covariates of every point to report (later points' blocks are a superset)
    wanted = list(dict.fromkeys(chosen + (P.legal(point) if by_point else [])))
    units = E.load_units(directory, wanted, cache=cache, workers=workers, log=log)
    policies = [policy] if policy else units.policies
    result: dict[str, Any] = {
        "measure_version": MEASURE_VERSION, "run": E.jsonable_spec(units), "treatment_point": str(point),
        "covariates": chosen, "legal_covariates": P.legal(point), "games": len(units.games),
        "finished_games": units.meta["finished_games"], "dropped": units.meta["dropped"],
        "state_features": units.meta.get("state_features"), "board_features": units.meta.get("board_features"),
        "draws": draws, "seed": seed, "metrics": {}}
    for metric in metrics:
        fitted = E.fit(units, point, chosen, metric, seed=seed)
        block = {"model": fitted.notes, "estimates": [E.policy_estimate(fitted, p, draws=draws, seed=seed)
                                                     for p in policies]}
        if versus:
            block["estimates"].append(E.paired_estimate(fitted, policies[0], versus, draws=draws, seed=seed))
        if paired:
            other = E.load_units(paired, chosen, cache=cache, workers=workers, log=log)
            fb = E.fit(other, point, chosen, metric, seed=seed)
            block["estimates"].append(E.cross_run_estimate(fitted, policies[0], fb, policy_b or policies[0],
                                                           draws=draws, seed=seed))
        result["metrics"][metric] = block
    if by_point:
        result["by_point"] = []
        for p in P.points_up_to(point):
            cov = P.legal(p)
            fitted = E.fit(units, p, cov, "win", seed=seed)
            result["by_point"].append({"point": str(p), "covariates": cov, "oos_r2": fitted.notes.get("oos_r2"),
                                       "estimates": [E.policy_estimate(fitted, q, draws=draws, seed=seed)
                                                     for q in policies]})
    if effects:
        result["power"] = _power_block(result["metrics"].get("win") or next(iter(result["metrics"].values())),
                                       effects)
    result["seconds"] = round(time.time() - started, 1)
    if write:
        report.write(Path(out) if out else Path(directory), "MEASURE", result, report.estimate_lines(result))
        if log:
            log(f"wrote {Path(out) if out else Path(directory)}/MEASURE.md ({result['seconds']}s)")
    return report.jsonable(result)


def _power_block(block: dict, effects, alpha: float = 0.05, power: float = 0.8) -> dict[str, Any]:
    from . import adjust as E
    return {"alpha": alpha, "power": power,
            "policies": {e["policy"]: E.power_table(e, list(effects), alpha=alpha, power=power)
                         for e in block["estimates"] if e.get("games")}}


def power(directory: str | Path, *, treatment_point: str, effects: tuple[float, ...], policy: str | None = None,
          covariates: str | list[str] | None = "auto", alpha: float = 0.05, power: float = 0.8,
          out: str | Path | None = None, **kwargs) -> dict[str, Any]:
    """Games needed to detect each effect on the excess, naive vs adjusted, from a pilot run."""
    from . import report
    result = estimate(directory, treatment_point=treatment_point, policy=policy, covariates=covariates,
                      by_point=False, write=False, **kwargs)
    result["power"] = _power_block(result["metrics"]["win"], effects, alpha, power)
    lines = [f"# Power: {result['run']['name']}", "",
             f"Treatment point {result['treatment_point']}, covariates {', '.join(result['covariates']) or 'none'}, "
             f"pilot of {result['games']} games.", ""] + report.power_lines(result["power"])
    report.write(Path(out) if out else Path(directory), "POWER", result, lines)
    return report.jsonable(result)


def maps(directories: list[str | Path], *, out: str | Path | None = None, **kwargs) -> dict[str, Any]:
    from . import report
    from .maps import maps as run_maps
    result = run_maps(directories, **kwargs)
    report.write(Path(out) if out else Path(directories[0]), "MAPS", result, report.maps_lines(result))
    return report.jsonable(result)


def decouple_runs(directories, **kwargs) -> dict[str, Any]:
    """Policy / seat / board decomposition of one or more runs (``measure.decouple.decouple``)."""
    from .decouple import decouple as run_decouple
    return run_decouple(directories, **kwargs)
