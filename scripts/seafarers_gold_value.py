"""Observational value of starting gold pips in Seafarers, from an experiments run directory.

    PYTHONPATH=src python scripts/seafarers_gold_value.py work/experiments/seafarers-maps-ns4p [--json OUT]

One observation per seat-game of a decided game (errored rows, rows without an
ok box score and truncated games, which have no winner, are skipped and
counted). Starting position, from the box score's setup picks
(``placements.pips_by_resource``: number-token pips of the land hexes next to
the seat's setup settlements; hidden fog hexes are sea at setup, so they count
nothing):

- ``normal_pips``: pips on the five resource terrains; ``gold_pips``: pips on
  gold fields; ``missing_types``: resource types (of 5) with no pips.

Model: logistic regression (IRLS) of win on [1, normal_pips, gold_pips,
missing_types, gold_pips x missing_types]. Coefficients get percentile CIs
from a cluster bootstrap that resamples games (``--cluster game``) or boards
(``--cluster board``: the rotations of one board share board and dice, so this
is the more conservative choice; ``--cluster both``, the default, reports both). The exchange
rate ``k = b_gold / b_normal`` says "one gold pip is worth about k normal pips"
for a seat missing no type; ``k_at_mean_missing`` uses the gold slope at the
mean ``missing_types``. When fewer than ``--min-gold`` seat-games start with
any gold pip the map is reported "not estimable" and nothing is fitted.

During-game view: Pearson (point-biserial) correlation of win with
``gold_received_share`` = gold cards received (all sources) / all bank cards
from production and discovery, plus the win rate with and without a starting
gold pip.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

RESOURCE_NAMES = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
FEATURES = ("intercept", "normal_pips", "gold_pips", "missing_types", "gold_x_missing")


def _rows(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def seat_observation(box: dict) -> dict[str, Any]:
    by_resource = box["placements"]["pips_by_resource"]
    normal = sum(by_resource.get(name, 0) for name in RESOURCE_NAMES)
    gold = by_resource.get("GOLD", 0)
    missing = sum(not by_resource.get(name) for name in RESOURCE_NAMES)
    received = sum((box["dice"]["gold"].get("received") or {}).values())
    flow_in = box["flow"]["in"]
    bank = box["flow"]["totals"]["produced"] + sum(
        sum((flow_in.get(cause) or {}).values()) for cause in ("discovery", "discovery_gold"))
    return {"won": int(box["outcome"]["won"]), "normal_pips": normal, "gold_pips": gold,
            "missing_types": missing, "gold_received": received,
            "gold_received_share": received / bank if bank else None}


def collect(directory: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    observations, skipped = [], {"errored": 0, "no_ok_stats": 0, "truncated": 0}
    for row in _rows(directory):
        stats = row.get("stats") or {}
        if row.get("outcome") == "error" or row.get("error") is not None:
            skipped["errored"] += 1
            continue
        if stats.get("status") != "ok":
            skipped["no_ok_stats"] += 1
            continue
        if stats["game"].get("truncated"):  # censored: no seat won, so no win label
            skipped["truncated"] += 1
            continue
        for seat in range(len(row["seats"])):
            observations.append({**seat_observation(stats["seats"][seat]), "game": row["task_id"],
                                 "board": row.get("board_index"), "policy": row["seats"][seat]})
    return observations, skipped


def design(observations: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[1.0, o["normal_pips"], o["gold_pips"], o["missing_types"], o["gold_pips"] * o["missing_types"]]
                  for o in observations], dtype=float)
    y = np.array([o["won"] for o in observations], dtype=float)
    return X, y


def fit_logistic(X: np.ndarray, y: np.ndarray, iterations: int = 100, ridge: float = 1e-6) -> tuple[np.ndarray, bool]:
    """Newton/IRLS maximum likelihood; a tiny ridge keeps a separated sample finite. Returns (beta, converged)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = p * (1 - p)
        hessian = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(hessian, X.T @ (y - p) - ridge * beta)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            return beta, True
    return beta, False


def _exchange(beta: np.ndarray, mean_missing: float) -> tuple[float | None, float | None]:
    if beta[1] == 0:
        return None, None
    return float(beta[2] / beta[1]), float((beta[2] + beta[4] * mean_missing) / beta[1])


def bootstrap(observations: list[dict[str, Any]], key: str, draws: int, seed: int) -> dict[str, Any]:
    clusters: dict[Any, list[int]] = {}
    for index, o in enumerate(observations):
        clusters.setdefault(o[key], []).append(index)
    groups = list(clusters.values())
    X, y = design(observations)
    rng = np.random.default_rng(seed)
    samples, ks, k_means, failed = [], [], [], 0
    for _ in range(draws):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        Xb, yb = X[pick], y[pick]
        if yb.min() == yb.max() or not Xb[:, 2].any():
            failed += 1
            continue
        beta, converged = fit_logistic(Xb, yb)
        if not converged:
            failed += 1
            continue
        samples.append(beta)
        k, k_mean = _exchange(beta, float(Xb[:, 3].mean()))
        if k is not None:
            ks.append(k)
            k_means.append(k_mean)
    interval = lambda values: ([round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]
                               if len(values) >= 20 else None)
    array = np.array(samples) if samples else np.empty((0, len(FEATURES)))
    return {"clusters": len(groups), "draws": draws, "failed_draws": failed,
            "ci95": {name: interval(array[:, i]) for i, name in enumerate(FEATURES)},
            "k_ci95": interval(ks), "k_at_mean_missing_ci95": interval(k_means)}


def _correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return None
    return round(float(np.corrcoef(xs, ys)[0, 1]), 4)


def analyse(observations: list[dict[str, Any]], *, draws: int = 1000, seed: int = 0, min_gold: int = 30,
            clusters: tuple[str, ...] = ("game", "board")) -> dict[str, Any]:
    with_gold = [o for o in observations if o["gold_pips"] > 0]
    without = [o for o in observations if o["gold_pips"] == 0]
    rate = lambda group: round(sum(o["won"] for o in group) / len(group), 4) if group else None
    shared = [o for o in observations if o["gold_received_share"] is not None]
    result: dict[str, Any] = {
        "seat_games": len(observations), "with_start_gold": len(with_gold),
        "win_rate_with_start_gold": rate(with_gold), "win_rate_without_start_gold": rate(without),
        "mean": {key: round(float(np.mean([o[key] for o in observations])), 3) if observations else None
                 for key in ("normal_pips", "gold_pips", "missing_types", "gold_received")},
        "gold_received_share_mean": round(float(np.mean([o["gold_received_share"] for o in shared])), 4)
                                    if shared else None,
        "corr_win_gold_received_share": _correlation([o["gold_received_share"] for o in shared],
                                                     [o["won"] for o in shared]),
    }
    if len(with_gold) < min_gold:
        result["model"] = {"status": "not estimable",
                           "reason": f"{len(with_gold)} seat-games start with a gold pip (< {min_gold})"}
        return result
    X, y = design(observations)
    beta, converged = fit_logistic(X, y)
    k, k_mean = _exchange(beta, float(X[:, 3].mean()))
    result["model"] = {
        "status": "fitted" if converged else "not converged", "features": list(FEATURES),
        "coefficients": {name: round(float(b), 4) for name, b in zip(FEATURES, beta)},
        "k_gold_per_normal_pip": None if k is None else round(k, 3),
        "k_at_mean_missing": None if k_mean is None else round(k_mean, 3),
        "bootstrap": {key: bootstrap(observations, key, draws, seed) for key in clusters},
    }
    return result


def gold_value(directory: Path, **kwargs) -> dict[str, Any]:
    observations, skipped = collect(directory)
    return {"directory": str(directory), "skipped": skipped, **analyse(observations, **kwargs)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-gold", type=int, default=30)
    parser.add_argument("--cluster", choices=("game", "board", "both"), default="both",
                        help="bootstrap resampling unit")
    parser.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args(argv)
    result = gold_value(args.directory, draws=args.draws, seed=args.seed, min_gold=args.min_gold,
                        clusters=("game", "board") if args.cluster == "both" else (args.cluster,))
    model = result.pop("model")
    for key, value in result.items():
        print(f"{key:<32}{value}")
    print(f"model: {model['status']}" + (f" ({model['reason']})" if "reason" in model else ""))
    if "coefficients" in model:
        for name, beta in model["coefficients"].items():
            cis = {key: boot["ci95"][name] for key, boot in model["bootstrap"].items()}
            print(f"  {name:<16}{beta:>9}  95% CI {cis}")
        print(f"  k = b_gold/b_normal: {model['k_gold_per_normal_pip']} "
              f"CI {({key: boot['k_ci95'] for key, boot in model['bootstrap'].items()})}")
        print(f"  k at mean missing:   {model['k_at_mean_missing']} "
              f"CI {({key: boot['k_at_mean_missing_ci95'] for key, boot in model['bootstrap'].items()})}")
        for key, boot in model["bootstrap"].items():
            print(f"  bootstrap by {key}: {boot['clusters']} clusters, {boot['failed_draws']}/{boot['draws']} draws failed")
    if args.json:
        args.json.write_text(json.dumps({**result, "model": model}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
