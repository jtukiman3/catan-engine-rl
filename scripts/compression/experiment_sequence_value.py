#!/usr/bin/env python3
"""Sequence value model, rungs 0-2: does game history predict wins beyond a snapshot?

Stages (deterministic, resumable; run in order):
  extract   re-walk the replays of each seqval-* experiment into per-turn rows
  fit       train constant, vp_only, linear, linear+traj, mlp+traj and gru (3 seeds each)
  evaluate  held-out metrics, paired game bootstraps and the pre-registered verdict
  report    REPORT.md + report.json from stored evaluation only

Spec: docs/superpowers/specs/2026-10-08-sequence-value-design.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import sequence_value_data as svd  # noqa: E402
import sequence_value_report as svr  # noqa: E402

SPECS = ("seqval-bbb", "seqval-bww", "seqval-bbw", "seqval-bwr")
TRAIN_SPECS = ("seqval-bbb", "seqval-bww", "seqval-bbw")
PANEL_SPEC = "seqval-bwr"
DEFAULT_OUTPUT = ROOT / "work" / "sequence-value-20261008"


def stage_extract(args) -> None:
    for name in args.specs:
        experiment_dir = Path(args.experiments) / name
        if not (experiment_dir / "spec.json").exists():
            raise SystemExit(f"{experiment_dir} has no spec.json; run the experiment first")
        summary = svd.extract_experiment(experiment_dir, Path(args.output) / name, workers=args.workers,
                                         chunk=args.chunk)
        print(json.dumps(summary, sort_keys=True))


def _concat(datasets: list[svd.Dataset]) -> svd.Dataset:
    """Several Dataset objects as one; game ids are re-indexed in order."""
    offset, games, game_id = 0, [], []
    for d in datasets:
        games += d.games
        game_id.append(d.game_id + offset)
        offset += len(d.games)
    first = datasets[0]
    if any(d.names != first.names or d.players != first.players for d in datasets):
        raise ValueError("datasets differ in feature names or player count")
    return svd.Dataset(names=first.names, features=np.concatenate([d.features for d in datasets]),
                       keys=np.concatenate([d.keys for d in datasets]), game_id=np.concatenate(game_id),
                       won=np.concatenate([d.won for d in datasets]),
                       production=np.concatenate([d.production for d in datasets]),
                       losses=np.concatenate([d.losses for d in datasets]), games=games, players=first.players)


def _training_data(output: Path, splits: tuple[str, ...] | None = None) -> svd.Dataset:
    return _concat([svd.load_rows(output / name, splits) for name in TRAIN_SPECS])


def _data_fingerprint(output: Path, specs: tuple[str, ...]) -> str:
    """sha256 over what the fit consumed: each spec's extract summary minus paths and timing-free counts only."""
    payload = []
    for name in specs:
        summary = json.loads((output / name / "extract.json").read_text())
        payload.append({k: summary[k] for k in ("spec", "experiment", "extracted", "outcomes", "chunk_files",
                                                 "extractor_version", "feature_version", "players")})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _check_meta(found: dict, expected: dict, path: Path) -> None:
    """A stored artifact is reused only when it was made from the same data and configuration."""
    differing = sorted(k for k in expected if found.get(k) != expected[k])
    if differing:
        raise SystemExit(f"{path} was made with different {', '.join(differing)} "
                         f"(stored {[found.get(k) for k in differing]}, now {[expected[k] for k in differing]}); "
                         f"delete it (or the whole fit/ directory) to refit")


def stage_fit(args) -> None:
    import sequence_value_models as svm
    output = Path(args.output)
    (output / "fit").mkdir(parents=True, exist_ok=True)
    data = _training_data(output, ("train", "val"))
    traj = svd.trajectory_features(data)
    fingerprint = _data_fingerprint(output, TRAIN_SPECS)
    base_meta = {"data": fingerprint, "epochs": args.epochs, "trajectory_features": list(svd.TRAJECTORY_FEATURES)}
    sweep_path = output / "fit" / "gru-sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text())
        _check_meta(sweep.get("meta", {}), base_meta, sweep_path)
    else:
        sweep = {"seed": 0, "epochs": args.epochs, "meta": base_meta, "results": {}}
        for hidden in svr.HIDDEN_SWEEP:
            path = output / "fit" / f"sweep-gru-h{hidden}-s0.pt"
            meta = {**base_meta, "model": "gru", "seed": 0, "hidden": hidden}
            started = time.perf_counter()
            if path.exists():
                fitted = svm.load(path)
                _check_meta(fitted.meta, meta, path)
            else:
                fitted = svm.train("gru", data, traj, seed=0, hidden=hidden, epochs=args.epochs)
                svm.save(fitted, path, meta)
            sweep["results"][str(hidden)] = {"val_loss": min(fitted.history), "best_epoch": fitted.best_epoch,
                                             "epochs_run": len(fitted.history),
                                             "seconds": round(time.perf_counter() - started, 1)}
            print(f"fit: gru hidden {hidden} val {min(fitted.history):.4f} "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
        sweep["chosen"] = int(min(sweep["results"], key=lambda h: (sweep["results"][h]["val_loss"], int(h))))
        sweep_path.write_text(json.dumps(sweep, indent=1, sort_keys=True))
    hidden = int(sweep["chosen"])
    summary = {"gru_hidden": hidden, "gru_sweep": sweep["results"], "epochs": args.epochs, "models": {},
               "data_fingerprint": fingerprint,
               "train_games": int(sum(g["split"] == "train" for g in data.games)),
               "val_games": int(sum(g["split"] == "val" for g in data.games)), "rows": int(len(data.won)),
               "trajectory_features": list(svd.TRAJECTORY_FEATURES)}
    for name in svr.MODELS:
        for seed in svr.SEEDS:
            path = output / "fit" / f"{name}-s{seed}.pt"
            meta = {**base_meta, "model": name, "seed": seed, "hidden": hidden if name == "gru" else None}
            started = time.perf_counter()
            if path.exists():
                fitted = svm.load(path)
                _check_meta(fitted.meta, meta, path)
                seconds = None
            else:
                sweep_fit = output / "fit" / f"sweep-gru-h{hidden}-s0.pt"
                if name == "gru" and seed == 0 and sweep_fit.exists():
                    fitted = svm.load(sweep_fit)  # the same seed and hidden size: identical to retraining
                    _check_meta(fitted.meta, meta, sweep_fit)
                    svm.save(fitted, path, meta)
                    seconds = sweep["results"][str(hidden)]["seconds"]
                else:
                    fitted = svm.train(name, data, traj, seed=seed, hidden=hidden, epochs=args.epochs)
                    svm.save(fitted, path, meta)
                    seconds = round(time.perf_counter() - started, 1)
                print(f"fit: {name} seed {seed} val {min(fitted.history) if fitted.history else None} "
                      f"{seconds}s", flush=True)
            summary["models"][f"{name}-s{seed}"] = {"val_loss": min(fitted.history) if fitted.history else None,
                                                    "best_epoch": fitted.best_epoch, "epochs_run": len(fitted.history),
                                                    "seconds": seconds}
    (output / "fit" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary["models"], sort_keys=True))


def _average(values: list):
    """Element-wise mean of equally shaped nested dicts/lists of numbers; None stays None."""
    first = values[0]
    if isinstance(first, dict):
        return {k: _average([v[k] for v in values]) for k in first}
    if isinstance(first, list):
        return [_average([v[i] for v in values]) for i in range(len(first))]
    if first is None or any(v is None for v in values):
        return None
    if isinstance(first, bool) or isinstance(first, str):
        return first
    return float(np.mean(values))


def _evaluate_block(fitted_by_model: dict, data: svd.Dataset, output: Path, label: str) -> dict:
    """Per model: seed-averaged metrics, per-seed metrics and paired game bootstraps on seed-mean per-game losses."""
    import sequence_value_models as svm
    traj = svd.trajectory_features(data)
    rounds = data.keys[:, 0] // data.players
    per_game, block = {}, {"metrics": {}, "per_seed": {}, "bootstrap": {}, "games": int(len(data.games)),
                           "rows": int(len(data.won))}
    for name, fits in fitted_by_model.items():
        losses, seeds = [], []
        for fitted in fits:
            p = svm.predict(fitted, data, traj)
            np.savez_compressed(output / "evaluate" / f"{label}-predictions-{name}-s{fitted.seed}.npz",
                                p=p.astype(np.float32), game_id=data.game_id, keys=data.keys, won=data.won)
            losses.append(svm.game_log_loss(p, data.won, data.game_id))
            seeds.append(svr.metrics(p, data.won, data.game_id, rounds))
        per_game[name] = np.mean(losses, axis=0)
        block["per_seed"][name] = seeds
        block["metrics"][name] = _average(seeds)
        block["metrics"][name]["rows"], block["metrics"][name]["games"] = seeds[0]["rows"], seeds[0]["games"]
    for a, b in svr.COMPARISONS:
        block["bootstrap"][f"{a}_minus_{b}"] = svr.paired_bootstrap(per_game[a], per_game[b])
    block["per_game_log_loss"] = {name: [float(v) for v in values] for name, values in per_game.items()}
    block["game_task_ids"] = [f"{g['spec']}/{g['task_id']}" for g in data.games]
    return block


def stage_evaluate(args) -> None:
    import sequence_value_models as svm
    output = Path(args.output)
    (output / "evaluate").mkdir(parents=True, exist_ok=True)
    fingerprint = _data_fingerprint(output, TRAIN_SPECS)
    fit_summary = json.loads((output / "fit" / "summary.json").read_text())
    _check_meta(fit_summary, {"data_fingerprint": fingerprint}, output / "fit" / "summary.json")
    fitted = {}
    for name in svr.MODELS:
        fitted[name] = []
        for seed in svr.SEEDS:
            path = output / "fit" / f"{name}-s{seed}.pt"
            one = svm.load(path)
            _check_meta(one.meta, {"data": fingerprint, "model": name, "seed": seed}, path)
            fitted[name].append(one)
    test_data = _training_data(output, ("test",))
    panel = svd.load_rows(output / PANEL_SPEC, ("test",))
    evaluation = {"in_distribution": _evaluate_block(fitted, test_data, output, "test"),
                  "panel": _evaluate_block(fitted, panel, output, "panel"),
                  "bootstrap": {"draws": svr.BOOTSTRAP_DRAWS, "seed": svr.BOOTSTRAP_SEED}, "seeds": list(svr.SEEDS),
                  "data_fingerprint": fingerprint, "panel_fingerprint": _data_fingerprint(output, (PANEL_SPEC,))}
    # Secondary, not pre-registered: the same metrics per training generator, because a lineup
    # whose Builder seat always wins makes its labels nearly trivial.
    evaluation["by_spec"] = {}
    for name in TRAIN_SPECS:
        subset = svd.load_rows(output / name, ("test",))
        evaluation["by_spec"][name] = _evaluate_block(fitted, subset, output, f"test-{name}")
    evaluation["verdict"] = svr.verdict(evaluation["in_distribution"]["bootstrap"], evaluation["panel"]["bootstrap"])
    (output / "evaluate" / "evaluation.json").write_text(json.dumps(evaluation, indent=1, sort_keys=True))
    print(json.dumps(evaluation["verdict"]))


def stage_report(args) -> None:
    output = Path(args.output)
    evaluation = json.loads((output / "evaluate" / "evaluation.json").read_text())
    fit = json.loads((output / "fit" / "summary.json").read_text())
    _check_meta(evaluation, {"data_fingerprint": _data_fingerprint(output, TRAIN_SPECS),
                             "panel_fingerprint": _data_fingerprint(output, (PANEL_SPEC,))},
                output / "evaluate" / "evaluation.json")
    _check_meta(fit, {"data_fingerprint": evaluation["data_fingerprint"]}, output / "fit" / "summary.json")
    games = {}
    for name in TRAIN_SPECS + (PANEL_SPEC,):
        summary = json.loads((output / name / "extract.json").read_text())
        extracted = svd.load_games(output / name)
        counts = {split: sum(g["split"] == split for g in extracted) for split in svd.SPLITS}
        winners = {}
        for g in extracted:
            policy = g["seats"][g["winner"]] if g.get("winner") is not None else "none"
            winners[policy] = winners.get(policy, 0) + 1
        games[name] = {**counts, "dropped": {k: v for k, v in summary["outcomes"].items() if k != "completed"},
                       "winner_policies": winners}
    strip = lambda block: {k: v for k, v in block.items() if k not in ("per_game_log_loss", "game_task_ids")}
    blocks = {key: strip(evaluation[key]) for key in ("in_distribution", "panel")}
    blocks["by_spec"] = {name: strip(block) for name, block in evaluation.get("by_spec", {}).items()}
    report = {"games": games, "features": list(svd.sr.SNAPSHOT_FEATURES), "trajectory_features": list(svd.TRAJECTORY_FEATURES),
              "in_distribution": blocks["in_distribution"], "panel": blocks["panel"], "by_spec": blocks["by_spec"],
              "verdict": evaluation["verdict"], "bootstrap": evaluation.get("bootstrap"), "fit": fit,
              "extractor_version": svd.sr.EXTRACTOR_VERSION, "feature_version": svd.FEATURE_VERSION,
              "commands": [f"PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/{n}.json"
                           for n in TRAIN_SPECS + (PANEL_SPEC,)]
              + [f"python scripts/experiment_sequence_value.py --output {output} {stage}"
                 for stage in ("extract", "fit", "evaluate", "report")]}
    (output / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    text = svr.render(report)
    (output / "REPORT.md").write_text(text)
    print(text)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    sub = parser.add_subparsers(dest="stage", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--experiments", default=str(ROOT / "work" / "experiments"))
    extract.add_argument("--specs", nargs="+", default=list(SPECS))
    extract.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    extract.add_argument("--chunk", type=int, default=50)
    extract.set_defaults(run=stage_extract)
    fit = sub.add_parser("fit")
    fit.add_argument("--epochs", type=int, default=40)
    fit.set_defaults(run=stage_fit)
    evaluate = sub.add_parser("evaluate")
    evaluate.set_defaults(run=stage_evaluate)
    report = sub.add_parser("report")
    report.set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
