"""Metrics, paired game bootstraps, the pre-registered verdict and the markdown report."""
from __future__ import annotations

import numpy as np

MODELS = ("constant", "vp_only", "linear", "linear_traj", "mlp_traj", "gru")
SEEDS = (0, 1, 2)
HIDDEN_SWEEP = (32, 64, 128)
ROUND_BUCKETS = (("0-5", 0, 5), ("6-12", 6, 12), ("13-20", 13, 20), ("21+", 21, 10**9))
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261008
MEANINGFUL = 0.010
COMPARISONS = (("gru", "mlp_traj"), ("gru", "linear_traj"), ("mlp_traj", "linear_traj"),
               ("linear_traj", "linear"), ("linear", "vp_only"))
EPS = 1e-7


def _game_mean(values: np.ndarray, game_id: np.ndarray) -> np.ndarray:
    """Mean of ``values`` per game id (NaN for ids without rows)."""
    count = np.bincount(game_id)
    total = np.bincount(game_id, weights=values, minlength=len(count))
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def _auc(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Rank AUC (Mann-Whitney) with tie handling; ``w`` weights every (positive, negative) pair by w_i * w_j."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=np.float64)
    positives = y == 1
    w_pos, w_neg = w[positives].sum(), w[~positives].sum()
    if w_pos == 0 or w_neg == 0:
        return float("nan")
    _, inverse = np.unique(p, return_inverse=True)          # groups of equal p, in ascending order
    group_pos = np.bincount(inverse, weights=w * positives)
    group_neg = np.bincount(inverse, weights=w * ~positives)
    below = np.cumsum(group_neg) - group_neg                 # negative weight strictly below each group
    return float((group_pos * (below + 0.5 * group_neg)).sum() / (w_pos * w_neg))


def metrics(p: np.ndarray, y: np.ndarray, game_id: np.ndarray, rounds: np.ndarray) -> dict:
    """Game-weighted log loss, Brier, AUC and decile calibration (row weight 1 / rows in its game), and log loss by round bucket."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    game_id = np.asarray(game_id)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    weight = 1.0 / np.bincount(game_id)[game_id] if len(game_id) else np.zeros(0)   # every game sums to one
    out = {"log_loss": float(np.nanmean(_game_mean(loss, game_id))),
           "brier": float(np.nanmean(_game_mean((p - y) ** 2, game_id))),
           "auc": _auc(p, y, weight), "rows": int(len(p)), "games": int(len(np.unique(game_id)))}
    edges = np.arange(11) / 10
    out["calibration"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        total = weight[mask].sum()
        out["calibration"].append({"lo": float(lo), "hi": float(hi), "rows": int(mask.sum()),
                                   "games": int(len(np.unique(game_id[mask]))),
                                   "mean_p": float((weight[mask] * p[mask]).sum() / total) if total > 0 else None,
                                   "rate": float((weight[mask] * y[mask]).sum() / total) if total > 0 else None})
    out["by_round_bucket"] = {}
    for label, lo, hi in ROUND_BUCKETS:
        mask = (rounds >= lo) & (rounds <= hi)
        if mask.any():
            per_game = _game_mean(loss[mask], game_id[mask])
            out["by_round_bucket"][label] = {"log_loss": float(np.nanmean(per_game)), "rows": int(mask.sum()),
                                             "games": int(len(np.unique(game_id[mask])))}
        else:
            out["by_round_bucket"][label] = {"log_loss": None, "rows": 0, "games": 0}
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Bootstrap over whole games of mean(a - b); a and b are per-game losses aligned by game."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[~np.isnan(diff)]
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(draws, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "games": int(len(diff)),
            "draws": int(draws), "seed": int(seed)}


def verdict(in_dist: dict, panel: dict) -> dict:
    """The pre-registered rule on the (GRU - MLP+traj) paired log loss difference."""
    key = "gru_minus_mlp_traj"
    detected = in_dist[key]["hi"] < 0
    meaningful = in_dist[key]["mean"] <= -MEANINGFUL
    robust = panel[key]["mean"] < 0
    if detected and meaningful and robust:
        conclusion = "history matters; proceed to rung 3"
    elif detected and meaningful:
        conclusion = "history matters in distribution but not on the unseen generator"
    elif detected:
        conclusion = "history adds little; prefer trajectory features"
    else:
        conclusion = "snapshot suffices at this data scale"
    return {"detected": bool(detected), "meaningful": bool(meaningful), "robust": bool(robust), "conclusion": conclusion}


def _table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)


def render(report: dict) -> str:
    """REPORT.md from the stored report dictionary (never recomputes anything)."""
    v = report["verdict"]
    parts = ["# Sequence value model, rungs 0–2 (base, 3 players, 10 VP, no domestic trade)", "",
             "Spec: docs/superpowers/specs/2026-10-08-sequence-value-design.md", "",
             f"**Verdict:** {v['conclusion']} (detected={v['detected']}, meaningful={v['meaningful']}, "
             f"robust={v['robust']}).", "", "## Games", ""]
    rows = [[spec, g.get("train", 0), g.get("val", 0), g.get("test", 0),
             ", ".join(f"{k}: {n}" for k, n in g.get("dropped", {}).items()) or "—",
             ", ".join(f"{k}: {n}" for k, n in sorted(g.get("winner_policies", {}).items())) or "—"]
            for spec, g in report["games"].items()]
    parts += [_table(rows, ["spec", "train", "val", "test", "dropped", "winners by policy"]), ""]
    for title, key in (("In-distribution test split", "in_distribution"), ("Unseen-generator panel (seqval-bwr)", "panel")):
        block = report[key]
        metric_rows = []
        for m in MODELS:
            entry = block["metrics"][m]
            buckets = entry.get("by_round_bucket", {})
            metric_rows.append([m, _fmt(entry["log_loss"]), _fmt(entry["auc"]), _fmt(entry["brier"])]
                               + [_fmt(buckets.get(label, {}).get("log_loss")) for label, _, _ in ROUND_BUCKETS])
        parts += [f"## {title}", "",
                  _table(metric_rows, ["model", "log loss", "AUC", "Brier"] + [f"rounds {label}" for label, _, _ in ROUND_BUCKETS]), "",
                  _table([[name, _fmt(b["mean"]), f"[{_fmt(b['lo'])}, {_fmt(b['hi'])}]"] for name, b in block["bootstrap"].items()],
                         ["paired difference (log loss)", "mean", "95% game bootstrap"]), ""]
        if "per_seed" in block:
            parts += [_table([[m] + [_fmt(s["log_loss"]) for s in block["per_seed"][m]] for m in MODELS],
                             ["model"] + [f"seed {s}" for s in range(len(block["per_seed"][MODELS[0]]))]), ""]
    by_spec = report.get("by_spec") or {}
    if by_spec:
        parts += ["## By training generator (test split; secondary, not pre-registered)", "",
                  "A lineup whose Builder seat always wins gives nearly trivial labels, so the "
                  "informative comparison is the one among equal generators.", ""]
        header = ["model"] + [f"{spec} log loss" for spec in by_spec]
        parts += [_table([[m] + [_fmt(block["metrics"][m]["log_loss"]) for block in by_spec.values()] for m in MODELS],
                         header), ""]
        key = "gru_minus_mlp_traj"
        parts += [_table([[spec, block["games"], _fmt(block["bootstrap"][key]["mean"]),
                           f"[{_fmt(block['bootstrap'][key]['lo'])}, {_fmt(block['bootstrap'][key]['hi'])}]"]
                          for spec, block in by_spec.items()],
                         ["spec", "test games", "gru − mlp_traj", "95% game bootstrap"]), ""]
    parts += ["## Setup", "", f"GRU hidden size chosen on validation: {report['fit'].get('gru_hidden')}", "",
              f"Snapshot features ({len(report['features'])}): " + ", ".join(report["features"]), "",
              f"Trajectory features ({len(report['trajectory_features'])}): " + ", ".join(report["trajectory_features"]), "",
              "Commands:", "", "```", *report["commands"], "```", ""]
    return "\n".join(parts)
