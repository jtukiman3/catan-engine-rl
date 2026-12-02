"""Capture and evaluate truncated value estimates on the trade-bank gold set."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trade_bank import _pool, check_load, load_points, load_snapshot, run_branch, seed_for
from .trade_bank_score import load_labels
from .trade_bank_value import FEATURE_NAMES, load_value


def multifidelity_estimate(w, v, n_cheap: int, n_full: int, rng=None) -> float:
    """Unbiased E[W] estimate using independent cheap and full bootstrap samples."""
    w, v = np.asarray(w, float), np.asarray(v, float)
    if w.shape != v.shape or w.ndim != 1 or not len(w):
        raise ValueError("w and v must be matching non-empty one-dimensional samples")
    if n_cheap < 1 or n_full < 1:
        raise ValueError("sample counts must be positive")
    rng = np.random.default_rng() if rng is None else rng
    cheap = rng.integers(0, len(w), n_cheap)
    full = rng.integers(0, len(w), n_full)
    return float(v[cheap].mean() + (w[full] - v[full]).mean())


def multifidelity_variance(w, v, n_cheap: int, n_full: int) -> tuple[float, float]:
    """Analytic variances of disjoint and shared-full-sample MF estimators.

    Samples are independent draws from the population represented by ``w`` and ``v``.
    The shared estimator averages V over the cheap and full draws, then adds the
    W-V correction averaged over the full draws.
    """
    w, v = np.asarray(w, float), np.asarray(v, float)
    if w.shape != v.shape or w.ndim != 1 or len(w) < 2:
        raise ValueError("w and v must be matching one-dimensional samples of length at least two")
    if n_cheap < 0 or n_full < 1:
        raise ValueError("n_cheap must be non-negative and n_full must be positive")
    correction = w - v
    var_v = np.var(v, ddof=1)
    var_correction = np.var(correction, ddof=1)
    disjoint = var_v / n_cheap + var_correction / n_full if n_cheap else float("nan")
    total = n_cheap + n_full
    covariance = np.cov(v, correction, ddof=1)[0, 1]
    shared = var_v / total + var_correction / n_full + 2 * covariance / total
    return float(disjoint), float(max(shared, 0.0))


def _capture_worker(args):
    bank, point, label, rounds_, limit_seeds = args
    blob = load_snapshot(Path(bank), point)
    branch_by_id = {b["id"]: b for b in point["branches"]}
    branches = list(label["branches"])
    missing = set(branches) - set(branch_by_id)
    if missing:
        raise ValueError(f"gold branches absent from bank point {point['id']}: {sorted(missing)}")
    k = min(label["k"], limit_seeds or label["k"])
    shape = (len(branches), k, len(rounds_), len(point["public_vp"]), len(FEATURE_NAMES))
    x = np.empty(shape, np.float32); winners = np.empty((len(branches), k), np.int8)
    vp5 = np.empty((len(branches), k, len(point["public_vp"])), np.int8)
    vp10 = np.empty_like(vp5); vp15 = np.empty_like(vp5); vpf = np.empty_like(vp5)
    horizon_time = np.empty((len(branches), k, len(rounds_)), np.float32)
    setup_time = np.empty((len(branches), k), np.float32)
    full_time = np.empty((len(branches), k), np.float32); mismatch = 0
    for bi, bid in enumerate(branches):
        for j in range(k):
            started = time.perf_counter()
            result = run_branch(blob, point, branch_by_id[bid], seed_for(point["id"], j), crn="semantic",
                                capture_rounds=rounds_)
            full_time[bi, j] = time.perf_counter() - started
            setup_time[bi, j] = result["t_setup"]
            winners[bi, j] = result["w"]
            for name, target in (("vp5", vp5), ("vp10", vp10), ("vp15", vp15), ("vpf", vpf)):
                target[bi, j] = result[name]
            for hi, h in enumerate(rounds_):
                x[bi, j, hi] = result["cap"][h]["x"]
                horizon_time[bi, j, hi] = result["cap"][h]["t"]
            old = label["branches"][bid][j]
            if any(result[key] != old[key] for key in ("w", "vp5", "vp10", "vp15", "vpf")):
                mismatch += 1
    return point["id"], {"x": x, "winner": winners, "vp5": vp5, "vp10": vp10, "vp15": vp15,
                         "vpf": vpf, "horizon_time": horizon_time, "setup_time": setup_time,
                         "full_time": full_time,
                         "branches": np.asarray(branches), "rounds": np.asarray(rounds_, np.int16),
                         "seat": np.int8(point["seat"]), "mismatches": np.int32(mismatch)}


def cmd_capture(args):
    check_load(force=args.force)
    bank, out_dir = Path(args.bank), Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    points = {p["id"]: p for p in load_points(bank)}
    labels = load_labels(Path(args.gold_labels))
    selected = [(points[pid], lab) for pid, lab in labels.items() if pid in points]
    selected.sort(key=lambda row: row[0]["id"])
    if args.limit_points: selected = selected[:args.limit_points]
    todo = [(str(bank), p, lab, tuple(args.rounds), args.limit_seeds) for p, lab in selected
            if not (out_dir / f"{p['id']}.npz").exists()]
    mismatch = 0
    with _pool(args.workers) as pool:
        for done, (point_id, arrays) in enumerate(pool.imap_unordered(_capture_worker, todo), 1):
            mismatch += int(arrays["mismatches"])
            np.savez_compressed(out_dir / f"{point_id}.npz", **arrays)
            print(f"{done}/{len(todo)} captured; determinism mismatches {mismatch}", flush=True)
    existing_mismatch = sum(int(np.load(out_dir / f"{p['id']}.npz")["mismatches"])
                            for p, _ in selected if (out_dir / f"{p['id']}.npz").exists())
    print(f"capture complete: {len(selected)} points, {existing_mismatch} winner/VP mismatches")


def _cluster_ci(values, clusters, seed=0):
    values = np.asarray(values, float)
    groups = defaultdict(list)
    for value, cluster in zip(values, clusters):
        if np.isfinite(value): groups[cluster].append(value)
    if not groups: return (float("nan"),) * 3
    means = np.array([np.mean(v) for v in groups.values()]); rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, len(means), (1000, len(means)))].mean(1)
    return float(means.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def _fmt_ci(ci):
    return f"{ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]"


def _vp_share(matrix):
    vp = np.maximum(0, matrix[:, FEATURE_NAMES.index("vp")]) + 1.0
    return vp / vp.sum()


def _predict_capture(data, kind, model):
    x = data["x"]
    out = np.empty(x.shape[:-1], np.float64)
    if kind == "vp-share":
        for index in np.ndindex(x.shape[:3]): out[index] = _vp_share(x[index])
    else:
        predict = load_value(model, kind)
        flat = x.reshape((-1, x.shape[-2], x.shape[-1]))
        out[:] = np.asarray(predict(list(flat))).reshape(out.shape)
    return out


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) and np.std(b) else float("nan")


def cmd_evaluate(args):
    points = {p["id"]: p for p in load_points(Path(args.bank))}
    labels = load_labels(Path(args.gold_labels)); records = []
    for point_id, label in labels.items():
        path = Path(args.cap_dir) / f"{point_id}.npz"
        if point_id not in points or not path.exists(): continue
        data = dict(np.load(path, allow_pickle=False)); p = points[point_id]
        branches = data["branches"].astype(str).tolist(); base = branches.index(p["baseline"]); seat = int(data["seat"])
        win = (data["winner"] == seat).astype(float)
        records.append({"point": p, "label": label, "data": data, "branches": branches,
                        "base": base, "seat": seat, "win": win})
    if not records: raise SystemExit("no matching capture files")
    rounds_ = records[0]["data"]["rounds"].astype(int).tolist()
    lines = [f"# Multi-fidelity trade-bank evaluation ({len(records)} gold points)", "",
             "The race estimator is intentionally dropped from this phase; only outcome value models are evaluated.", ""]
    missing_setup = [r for r in records if "setup_time" not in r["data"]]
    if missing_setup:
        lines += [f"> **Warning:** {len(missing_setup)} capture file(s) predate `setup_time`; setup cost is assumed to be 0 for those files.", ""]
    recommendation = None
    for kind in ("logistic", "mlp", "vp-share"):
        for record in records: record["value"] = _predict_capture(record["data"], kind, args.model)
        for hi, horizon in enumerate(rounds_):
            pair_rows = []
            for ri, r in enumerate(records):
                for bi, bid in enumerate(r["branches"]):
                    if bi == r["base"]: continue
                    dv = r["value"][bi, :, hi, r["seat"]] - r["value"][r["base"], :, hi, r["seat"]]
                    dw = r["win"][bi] - r["win"][r["base"]]
                    k = min(len(dv), len(dw)); dv, dw = dv[:k], dw[:k]
                    pair_rows.append({"record": ri, "bid": bid, "dv": dv, "dw": dw,
                                      "cluster": (r["point"]["map"], r["point"]["board_index"]),
                                      "bias": float(dv.mean()-dw.mean())})
            var_v = np.mean([np.var(q["dv"], ddof=1) for q in pair_rows if len(q["dv"]) > 1])
            var_w = np.mean([np.var(q["dw"], ddof=1) for q in pair_rows if len(q["dw"]) > 1])
            lines += [f"## {kind}, H={horizon}", "",
                      "| paired quantity | per-seed variance |", "|---|---:|",
                      f"| ΔV | {var_v:.6f} |", f"| ΔW | {var_w:.6f} |",
                      f"| variance ratio ΔV / ΔW | {var_v/var_w if var_w else float('nan'):.4f} |", "",
                      "### Cheap-only bias", "", "| slice | bias vs gold (board-clustered 95% CI) |", "|---|---:|"]
            slices = {"overall": pair_rows}
            for field in ("map", "kind", "phase"):
                for value in sorted(set(records[q["record"]]["point"].get(field, "unknown") for q in pair_rows)):
                    slices[f"{field}={value}"] = [q for q in pair_rows
                                                  if records[q["record"]]["point"].get(field, "unknown") == value]
            for name, rows in slices.items():
                lines.append(f"| {name} | {_fmt_ci(_cluster_ci([q['bias'] for q in rows], [q['cluster'] for q in rows]))} |")
            gold_means = [q["dw"].mean() for q in pair_rows]; value_means = [q["dv"].mean() for q in pair_rows]
            top, ceiling, propose = [], [], 0
            for r in records:
                if r["point"]["kind"] != "propose": continue
                propose += 1; seat = r["seat"]; base = r["base"]
                means_v = (r["value"][:, :, hi, seat] - r["value"][base, :, hi, seat]).mean(1)
                means_w = (r["win"] - r["win"][base]).mean(1)
                top.append(int(np.argmax(means_v) == np.argmax(means_w)))
                k = r["win"].shape[1]; half = min(32, k // 2)
                if half:
                    a = (r["win"][:, :half] - r["win"][base, :half]).mean(1)
                    b = (r["win"][:, half:2*half] - r["win"][base, half:2*half]).mean(1)
                    ceiling.append(int(np.argmax(a) == np.argmax(b)))
            lines += ["", "### Ranking", "", "| measure | value |", "|---|---:|",
                      f"| branch-level correlation | {_corr(value_means, gold_means):.4f} |",
                      f"| propose top-choice agreement ({propose} points) | {np.mean(top) if top else float('nan'):.3f} |",
                      f"| independent K=32-half ceiling | {np.mean(ceiling) if ceiling else float('nan'):.3f} |", "",
                      "### Multi-fidelity budgets", "",
                      "Analytic variances assume independent seed draws. The control-variate estimator reuses each full seed's ΔV in the V mean; both estimators are unbiased by construction.", "",
                      "| budget | n cheap | n full | mean plain variance | mean MF variance | MF SE ratio | mean reuse/CV variance | reuse/CV SE ratio |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|"]
            cheap_cost = np.mean([
                (r["data"]["setup_time"].mean() if "setup_time" in r["data"] else 0.0)
                + r["data"]["horizon_time"][:, :, hi].mean()
                for r in records
            ])
            full_cost = np.mean([r["data"]["full_time"].mean() for r in records])
            for budget in (8, 16):
                plain_vars = [np.var(q["dw"], ddof=1) / budget for q in pair_rows]
                plain = float(np.mean(plain_vars))
                for n_full in (1, 2, 4, 8):
                    if n_full > budget: continue
                    n_cheap = int((budget * full_cost - n_full * full_cost) // max(cheap_cost, 1e-9))
                    variances = [multifidelity_variance(q["dw"], q["dv"], n_cheap, n_full)
                                 for q in pair_rows]
                    mf_variance = float(np.mean([row[0] for row in variances])) if n_cheap else float("nan")
                    cv_variance = float(np.mean([row[1] for row in variances]))
                    mf_ratio = math.sqrt(mf_variance / plain) if plain > 0 and np.isfinite(mf_variance) else float("nan")
                    cv_ratio = math.sqrt(cv_variance / plain) if plain > 0 else float("nan")
                    mf_text = f"{mf_variance:.6f}" if np.isfinite(mf_variance) else "—"
                    ratio_text = f"{mf_ratio:.3f}" if np.isfinite(mf_ratio) else "—"
                    lines.append(f"| {budget} | {n_cheap} | {n_full} | {plain:.6f} | {mf_text} | {ratio_text} | {cv_variance:.6f} | {cv_ratio:.3f} |")
                    for ratio, variant in ((mf_ratio, "disjoint MF"), (cv_ratio, "reuse/CV MF")):
                        candidate = (ratio, kind, horizon, budget, n_cheap, n_full, variant)
                        if np.isfinite(ratio) and (recommendation is None or candidate < recommendation):
                            recommendation = candidate
            lines.append("")
    if recommendation:
        ratio, kind, horizon, budget, n_cheap, n_full, variant = recommendation
        lines += ["## Recommendation", "",
                  f"Use **{kind} at H={horizon}** with **{variant}**, **n_cheap={n_cheap}, n_full={n_full}** "
                  f"for a {budget}-full-play-out budget (estimated SE ratio {ratio:.3f} vs plain full play-outs).", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_mf")
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--bank", required=True); capture.add_argument("--gold-labels", required=True)
    capture.add_argument("--out-dir", required=True); capture.add_argument("--rounds", default="3,6,10")
    capture.add_argument("--workers", type=int, default=2); capture.add_argument("--limit-points", type=int, default=0)
    capture.add_argument("--limit-seeds", type=int, default=0); capture.add_argument("--force", action="store_true")
    capture.set_defaults(func=cmd_capture)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--bank", required=True); evaluate.add_argument("--gold-labels", required=True)
    evaluate.add_argument("--cap-dir", required=True); evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--out", required=True); evaluate.set_defaults(func=cmd_evaluate)
    args = parser.parse_args(argv)
    if args.command == "capture": args.rounds = [int(x) for x in args.rounds.split(",") if x]
    args.func(args)


if __name__ == "__main__":
    main()
