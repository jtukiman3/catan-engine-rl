"""State-compression analysis of any experiments-framework run: which parts of the state matter.

    PYTHONPATH=src python -m catan_engine.compression analyze <run-dir> [--out DIR] [--max-games N]
    PYTHONPATH=src python -m catan_engine.compression compare <run-dir-A> <run-dir-B> [--out DIR]

``analyze`` re-walks the run's replays (verified against the stored outcomes), samples rows from
each seat's own view, fits win-prediction models (constant, own VP, ridge on all fields, PLS-d,
an L1 path, forward selection) on board-held-out splits and writes ``COMPRESSION.md`` and
``compression.json``: the most informative fields and groups, PLS components named by their
fields, the same by game stage, an information curve, and a bootstrap stability score for every
importance claim. ``compare`` shows which fields' distributions and win-weights differ between two
runs (for example policy A vs policy B). Design: docs/superpowers/specs/2026-12-01-compression-module-design.md.

Modules: ``extract`` (replays -> cached float32 rows), ``fit`` (models and metrics), ``interpret``
(importance, stages, stability), ``compare``, ``report``. Needs numpy and scipy
(``pip install -e .[compression]``).
"""
from __future__ import annotations

from pathlib import Path
import resource
import time
from typing import Any

ANALYSIS_VERSION = 1


def feature_sets(corpus) -> list[tuple[str, Any, list[str], str]]:
    """(name, matrix, names, own-VP field) for every feature set the corpus supports."""
    from .groups import pool
    out = []
    if corpus.b56 is not None:
        out.append(("b56", corpus.b56, corpus.b56_names, "vp"))
    pooled, pooled_names = pool(corpus.X, corpus.names)
    out.append(("pooled", pooled, pooled_names, "hand.true_vp"))
    out.append(("flat", corpus.X, corpus.names, "hand.true_vp"))
    return out


def _memory() -> tuple[int, int]:
    """Peak resident memory in MB of this process and of its largest finished child (Linux: KB units)."""
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)


def analyze(directory: str | Path, *, out: str | Path | None = None, max_games: int | None = None,
            rows_per_game: int | None = None, boots: int | None = None, seed: int | None = None,
            workers: int | None = None, cache: str | Path | bool | None = None, sets: list[str] | None = None,
            log=None) -> dict[str, Any]:
    """Analyse one run; writes COMPRESSION.md + compression.json to ``out`` (default: the run dir)."""
    import numpy as np
    from . import extract as ex
    from . import interpret
    from . import report
    started = time.time()
    directory = Path(directory)
    seed = ex.DEFAULT_SEED if seed is None else seed
    corpus = ex.extract(directory, rows_per_game=rows_per_game or ex.DEFAULT_ROWS_PER_GAME, max_games=max_games,
                        seed=seed, workers=workers, cache=cache, log=log)
    board_of_game = np.array([g["board_index"] for g in corpus.games])
    available = feature_sets(corpus)
    missing = sorted(set(sets or ()) - {name for name, *_ in available})
    if missing:
        raise ValueError(f"feature set(s) {', '.join(missing)} not available for this run "
                         f"(available: {', '.join(name for name, *_ in available)}; b56 is Base without C&K only)")
    results = {}
    for name, X, names, own_vp in available:
        if sets and name not in sets:
            continue
        results[name] = interpret.analyse(X, names, corpus.won, corpus.game, corpus.rounds, board_of_game,
                                          feature_set=name, own_vp=own_vp, seed=seed,
                                          boots=interpret.DEFAULT_BOOTS if boots is None else boots, log=log)
    rules = corpus.meta["rules"]
    meta = corpus.meta
    mem, child = _memory()
    result = {
        "analysis_version": ANALYSIS_VERSION,
        "run": {"path": str(directory), "name": meta.get("name"), "identity": meta.get("identity"),
                "scenario": rules["scenario"], "players": meta["players"],
                "cities_knights": bool(rules.get("cities_knights")), "lineup": meta.get("lineup"),
                "board_mode": meta.get("board_mode")},
        "extraction": {"games": meta["games"], "rows": int(len(corpus.won)), "rows_per_game": meta["rows_per_game"],
                       "max_games": meta["max_games"], "finished_games": meta["finished_games"],
                       "skipped": meta["skipped"], "dropped": meta["dropped"], "seconds": meta["seconds"],
                       "seed": seed, "cache": meta.get("cache"), "fields": len(corpus.names)},
        "feature_sets": results,
        "seconds": round(time.time() - started, 1), "peak_memory_mb": mem, "peak_children_memory_mb": child,
    }
    target = directory if out is None else Path(out)
    report.write(target, result)
    if log:
        log(f"wrote {target / 'COMPRESSION.md'} and compression.json ({result['seconds']}s, peak {mem} MB)")
    return report.jsonable(result)


def compare(directory_a: str | Path, directory_b: str | Path, **kwargs) -> dict[str, Any]:
    from .compare import compare as run_compare
    return run_compare(directory_a, directory_b, **kwargs)
