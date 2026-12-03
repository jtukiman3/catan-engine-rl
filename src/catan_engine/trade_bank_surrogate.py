"""Surrogate labelling, gold bias checks, and sample sizing for the trade bank."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trade_bank import (GOLD_BOARDS, check_load, label_order, label_selected, load_layouts,
                         load_points, load_snapshot, seed_for, run_branch)
from .trade_bank_score import (Labelled, cluster_ci, fit_lambda, fmt, load_labels,
                               rule_choices, rule_point_values, wmean)
from .trade_bank_value import load_value


_MODEL_PATH: str | None = None
_PREDICT = None


def _predictor(path: str):
    global _MODEL_PATH, _PREDICT
    if _PREDICT is None or _MODEL_PATH != path:
        import torch
        torch.set_num_threads(1)
        _PREDICT = load_value(path, "mlp")
        _MODEL_PATH = path
    return _PREDICT


def _surrogate_worker(args):
    bank, point, k, model_path, stop, feats_dir = args
    try:
        started = time.time()
        blob = load_snapshot(Path(bank), point)
        predict = _predictor(model_path)
        horizons = (6, 10)
        branches, arrays = {}, []
        for branch in point["branches"]:
            runs = []
            branch_x = []
            for j in range(k):
                result = run_branch(blob, point, branch, seed_for(point["id"], j), crn="semantic",
                                    capture_rounds=horizons, stop_after_rounds=stop)
                matrices = [np.asarray(result["cap"][h]["x"], np.float32) for h in horizons]
                values = predict(matrices)
                result["v6"], result["v10"] = values[0].tolist(), values[1].tolist()
                result.pop("cap")
                result.pop("t_setup")
                runs.append(result)
                branch_x.append(matrices)
            branches[branch["id"]] = runs
            arrays.append(branch_x)
        features = np.asarray(arrays, dtype=np.float16)
        feat_path = Path(feats_dir) / f"{point['id']}.npz"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feat_path, x=features,
                            branches=np.asarray([b["id"] for b in point["branches"]]),
                            rounds=np.asarray(horizons, np.int16), seat=np.int8(point["seat"]))
        return {"id": point["id"], "map": point["map"], "k": k, "crn": "semantic",
                "target": "v10", "stop": stop, "branches": branches,
                "seconds": round(time.time() - started, 2)}
    except Exception as error:  # pragma: no cover - worker failures are serialized for resume
        import traceback
        return {"id": point["id"], "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-1500:]}


def cmd_label(args) -> None:
    check_load(force=args.force)
    bank, out = Path(args.bank), Path(args.out)
    all_points = load_points(bank)
    selected = []
    if args.holdout_all:
        selected.extend(label_order([p for p in all_points if p["board_index"] >= 200]))
    if args.dev:
        dev = label_order([p for p in all_points if p["board_index"] < 150
                           and p["board_index"] not in GOLD_BOARDS])
        selected.extend(dev[:args.dev])
    if not selected:
        raise SystemExit("select points with --holdout-all and/or --dev N")
    seen = set()
    selected = [p for p in selected if not (p["id"] in seen or seen.add(p["id"]))]
    if args.limit:
        selected = selected[:args.limit]
    feats_dir = Path(str(out) + ".feats")
    label_selected(
        bank, out, selected, k=args.k, workers=args.workers, crn="semantic",
        worker=_surrogate_worker,
        task_factory=lambda point, _index: (str(bank), point, args.k, str(Path(args.model).resolve()),
                                            args.stop, str(feats_dir)),
        resume_fields={"target": "v10", "stop": args.stop},
    )


def variance_decomposition(values, boards, mc_variances) -> dict[str, float]:
    """Method-of-moments components for board / point-within-board / Monte Carlo variance."""
    y = np.asarray(values, dtype=float)
    mc = np.asarray(mc_variances, dtype=float)
    if y.ndim != 1 or mc.shape != y.shape or len(boards) != len(y):
        raise ValueError("values, boards, and mc_variances must be matching one-dimensional data")
    ok = np.isfinite(y) & np.isfinite(mc)
    y, mc = y[ok], mc[ok]
    board_array = np.empty(len(boards), dtype=object)
    board_array[:] = list(boards)
    board_array = board_array[ok]
    groups = defaultdict(list)
    for index, board in enumerate(board_array):
        groups[board].append(index)
    if not groups:
        return {"board": float("nan"), "point": float("nan"), "mc": float("nan")}
    if len(y) < 2:
        return {"board": 0.0, "point": 0.0, "mc": float(np.mean(mc))}
    within_ss = 0.0
    mc_within_ss = 0.0
    board_means, board_noise = [], []
    for indices in groups.values():
        index = np.asarray(indices)
        n = len(index)
        board_means.append(float(y[index].mean()))
        within_ss += float(np.sum((y[index] - y[index].mean()) ** 2))
        mc_within_ss += float((1 - 1 / n) * mc[index].sum()) if n else 0.0
    within_df = len(y) - len(groups)
    point = max(0.0, (within_ss - mc_within_ss) / within_df) if within_df else 0.0
    for indices in groups.values():
        index = np.asarray(indices)
        board_noise.append((point + float(mc[index].mean())) / len(index))
    between = float(np.var(board_means, ddof=1)) if len(board_means) > 1 else 0.0
    board = max(0.0, between - float(np.mean(board_noise)))
    return {"board": board, "point": point, "mc": float(mc.mean())}


def _half_width(components: dict[str, float], n: int, board_count: int) -> float:
    if not n or not board_count:
        return float("nan")
    points_per_board = n / board_count
    variance = (points_per_board * components["board"] + components["point"] + components["mc"]) / n
    return 1.96 * math.sqrt(max(0.0, variance))


def cmd_sizing(args) -> None:
    bank = Path(args.bank)
    points = {p["id"]: p for p in load_points(bank)}
    labels = load_labels(Path(args.labels))
    items = [Labelled(points[pid], label, label.get("target", "win")) for pid, label in labels.items()
             if pid in points and points[pid]["split"] == args.split
             and points[pid]["board_index"] not in GOLD_BOARDS]
    layouts = load_layouts(bank)
    fitted = fit_lambda(items)
    choices = rule_choices(items, layouts, fitted if fitted.get("coef") else None)
    lines = [f"# Surrogate sizing ({args.split}, {len(items)} points)", "",
             "Variance components are method-of-moments estimates on unweighted per-point rule−TTB contrasts. "
             "The target is a pooled 95% half-width of 0.005.", "",
             "| kind | rule | points | K | board var | point var | MC var | points needed at K | alternative K at current N | per-map half-width |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    target_variance = (.005 / 1.96) ** 2
    for kind in ("propose", "respond"):
        kind_items = [item for item in items if item.point["kind"] == kind]
        for name in choices[kind]:
            if name == "ttb":
                continue
            vals, mcvars, boards, maps, ks = [], [], [], [], []
            for item in kind_items:
                pid = item.point["id"]
                branch, baseline = choices[kind][name][pid], choices[kind]["ttb"][pid]
                if branch not in item.win or baseline not in item.win:
                    continue
                seed_values = item.win[branch][:, item.seat] - item.win[baseline][:, item.seat]
                vals.append(float(seed_values.mean()))
                mcvars.append(float(np.var(seed_values, ddof=1) / item.k) if item.k > 1 else 0.0)
                boards.append((item.point["map"], item.point["board_index"]))
                maps.append(item.point["map"]); ks.append(item.k)
            if not vals:
                continue
            components = variance_decomposition(vals, boards, mcvars)
            n, board_count = len(vals), len(set(boards))
            q = n / board_count
            coefficient = q * components["board"] + components["point"] + components["mc"]
            needed = max(1, math.ceil(coefficient / target_variance))
            current_k = int(round(float(np.mean(ks))))
            seed_variance = components["mc"] * current_k
            denominator = n * target_variance - q * components["board"] - components["point"]
            alt_k = math.ceil(seed_variance / denominator) if denominator > 0 and seed_variance > 0 else \
                (1 if denominator > 0 else math.inf)
            map_widths = []
            for map_name in sorted(set(maps)):
                idx = [i for i, value in enumerate(maps) if value == map_name]
                comp = variance_decomposition([vals[i] for i in idx], [boards[i] for i in idx],
                                              [mcvars[i] for i in idx])
                map_widths.append(f"{map_name} {_half_width(comp, len(idx), len(set(boards[i] for i in idx))):.4f}")
            alt_text = "∞" if math.isinf(alt_k) else str(alt_k)
            lines.append(f"| {kind} | {name} | {n} | {current_k} | {components['board']:.6g} | "
                         f"{components['point']:.6g} | {components['mc']:.6g} | {needed} | {alt_text} | "
                         f"{'; '.join(map_widths)} |")
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)


def _gold_surrogate_labels(labels: dict[str, dict], cap_dir: Path, model: Path) -> dict[str, dict]:
    predict = load_value(model, "mlp")
    out = {}
    for point_id, label in labels.items():
        path = cap_dir / f"{point_id}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        horizons = list(map(int, data["rounds"]))
        if 6 not in horizons or 10 not in horizons:
            raise ValueError(f"{path} does not contain horizons 6 and 10")
        branches = list(map(str, data["branches"]))
        record = {"id": point_id, "map": label["map"], "k": label["k"], "crn": label.get("crn", "semantic"),
                  "target": "v10", "branches": {}}
        for bi, branch in enumerate(branches):
            matrices = [data["x"][bi, j, horizons.index(h)] for j in range(label["k"]) for h in (6, 10)]
            predictions = predict(matrices)
            runs = []
            for j, old in enumerate(label["branches"][branch]):
                run = dict(old)
                run["v6"] = predictions[2 * j].tolist()
                run["v10"] = predictions[2 * j + 1].tolist()
                run["stopped_v6"] = old["rounds"] >= 6
                run["stopped_v10"] = old["rounds"] >= 10
                runs.append(run)
            record["branches"][branch] = runs
        out[point_id] = record
    return out


def _average_ranks(values: list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def cmd_goldcheck(args) -> None:
    bank = Path(args.bank)
    points = {p["id"]: p for p in load_points(bank)}
    labels = load_labels(Path(args.gold_labels))
    surrogate = _gold_surrogate_labels(labels, Path(args.cap_dir), Path(args.model))
    common = [pid for pid in labels if pid in points and pid in surrogate]
    win_items = [Labelled(points[pid], labels[pid], "win") for pid in common]
    layouts = load_layouts(bank)
    fitted = fit_lambda(win_items)
    rule_fit = fitted if fitted.get("coef") else None
    win_values = rule_point_values(win_items, layouts, rule_fit)
    lines = [f"# Gold surrogate rule-bias check ({len(common)} points)", "",
             "J uses the gold set's stratum weights. Confidence intervals resample boards.", ""]
    correlations = []
    for target in ("v6", "v10"):
        value_items = [Labelled(points[pid], surrogate[pid], target) for pid in common]
        value_values = rule_point_values(value_items, layouts, rule_fit)
        item_by_id = {item.point["id"]: item for item in win_items}
        lines += [f"## Target {target}", "",
                  "| kind | rule | J_W | J_V | J_V − J_W (95% CI) | rule−TTB W | rule−TTB V | contrast bias (95% CI) |",
                  "|---|---|---:|---:|---|---:|---:|---|"]
        for kind in ("propose", "respond"):
            jw_rank, jv_rank = [], []
            for name in win_values[kind]:
                pids = [pid for pid in win_values[kind][name] if pid in item_by_id
                        and math.isfinite(win_values[kind][name][pid])
                        and math.isfinite(value_values[kind][name][pid])]
                weights = [item_by_id[pid].point["weight"] for pid in pids]
                clusters = [(item_by_id[pid].point["map"], item_by_id[pid].point["board_index"]) for pid in pids]
                w = [win_values[kind][name][pid] for pid in pids]
                v = [value_values[kind][name][pid] for pid in pids]
                wr = [win_values[kind][name][pid] - win_values[kind]["ttb"][pid] for pid in pids]
                vr = [value_values[kind][name][pid] - value_values[kind]["ttb"][pid] for pid in pids]
                jw, jv = wmean(w, weights), wmean(v, weights)
                jw_rank.append(jw); jv_rank.append(jv)
                bias = cluster_ci([a - b for a, b in zip(v, w)], clusters, weights)
                contrast_bias = cluster_ci([a - b for a, b in zip(vr, wr)], clusters, weights)
                lines.append(f"| {kind} | {name} | {jw:+.4f} | {jv:+.4f} | {fmt(bias)} | "
                             f"{wmean(wr, weights):+.4f} | {wmean(vr, weights):+.4f} | {fmt(contrast_bias)} |")
            if len(jw_rank) > 1:
                rho = float(np.corrcoef(_average_ranks(jw_rank), _average_ranks(jv_rank))[0, 1])
                correlations.append((target, kind, rho))
        lines.append("")
    lines += ["## Ranking agreement", ""]
    lines += [f"- {target} {kind}: Spearman ρ = {rho:.3f}" for target, kind, rho in correlations]
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_surrogate")
    sub = parser.add_subparsers(dest="command", required=True)
    label = sub.add_parser("label")
    label.add_argument("--bank", required=True); label.add_argument("--model", required=True)
    label.add_argument("--out", required=True); label.add_argument("--k", type=int, default=8)
    label.add_argument("--stop", type=int, default=10); label.add_argument("--holdout-all", action="store_true")
    label.add_argument("--dev", type=int, default=0); label.add_argument("--limit", type=int, default=0)
    label.add_argument("--workers", type=int, default=2); label.add_argument("--force", action="store_true")
    label.set_defaults(func=cmd_label)
    gold = sub.add_parser("goldcheck")
    gold.add_argument("--bank", required=True); gold.add_argument("--gold-labels", required=True)
    gold.add_argument("--cap-dir", required=True); gold.add_argument("--model", required=True)
    gold.add_argument("--out", required=True); gold.set_defaults(func=cmd_goldcheck)
    sizing = sub.add_parser("sizing")
    sizing.add_argument("--bank", required=True); sizing.add_argument("--labels", required=True)
    sizing.add_argument("--split", choices=("dev", "holdout"), default="dev")
    sizing.add_argument("--out", required=True); sizing.set_defaults(func=cmd_sizing)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
