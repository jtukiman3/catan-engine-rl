"""CMA-ES tuning of the Base Builder's value weights: fixed (10) vs phased (20) arms.

Research only; never changes playable defaults. Protocol (registered in
work/builder-tuning-20261006/protocol.json before the first game, refused if
it changes):

* Parameters are log multipliers of the default weights (VP fixed at 20):
  weight = default * exp(clip(x, -3, 3)). Arm ``fixed``: x in R^10. Arm
  ``phased``: x in R^20 (early then late), interpolated by lead-VP progress
  (``builder_params.progress``). Both start at x = 0 (the default Builder).
* Optimizer: CMA-ES (scripts/builder_cma.py), sigma0 0.5, lambda 12 in both
  arms; generation 0 injects the 2026-10-05 prior 3p and 4p weights (phased:
  early = late = prior) in place of two samples. The CMA mean is evaluated each
  generation as an extra, non-updating "center" candidate.
* Fitness: mean over four panels of the focal's win-rate excess over fair share
  (truncated or errored games count as non-wins):
  local3/local4: this engine, base 3p/4p, seeded random boards, the candidate in
  one seat and default Builder elsewhere, every seat rotation;
  ext3/ext4: pinned Catanatron vs ValueFunction (scripts/builder_tuning_external.py),
  every seat. MCTS is never in the fitness.
* Common random numbers: every candidate of a generation (both arms) plays the
  same boards, dice seeds and seats; boards are fresh each generation.
* Seeds: training, validation and holdout sets are disjoint (checked).

    train [--generations G] [--workers W]   interleaves the arms, resumable
    validate [--workers W]                  references + per-arm finalists
    external-holdout [--manifest M]         VF 3p/4p and AlphaBeta 3p holdout (sealed)
    status
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

TREE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TREE / "src"), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402

from builder_cma import CMAES  # noqa: E402
from catan_engine.builder_params import DEFAULT_WEIGHTS, WEIGHT_NAMES  # noqa: E402
from catan_engine.experiments import _derive  # noqa: E402

OUT = Path(os.environ.get("BUILDER_TUNING_DIR", TREE.parents[0]))  # work/builder-tuning-20261006
EXT_PY = TREE / "work/external-benchmark-20261005/venv/bin/python"
EXT_SCRIPT = TREE / "scripts/training/builder_tuning_external.py"

PROTOCOL = {
    "version": 1,
    "arms": {"fixed": 10, "phased": 20},
    "parameterization": "weight = default * exp(clip(x, -3, 3)); phased x = early(10) + late(10); progress lead-vp-v1",
    "default_weights": DEFAULT_WEIGHTS,
    "optimizer": {"method": "CMA-ES (Hansen 2016 defaults, maximize)", "sigma0": 0.5, "lambda": 12,
                  "mean0": "zeros (default Builder)", "seed": {"fixed": 61, "phased": 62},
                  "inject_generation0": ["prior-3p-20261005", "prior-4p-20261005"],
                  "center": "CMA mean evaluated each generation, not used in the update"},
    "fitness": "mean over panels of (wins/games - 1/players); truncated/errored games are non-wins",
    "panels": {
        "local3": {"engine": "catan_engine python", "players": 3, "boards": 50, "seating": "all_rotations",
                   "rivals": "builder", "board_base": 71000000},
        "local4": {"engine": "catan_engine python", "players": 4, "boards": 40, "seating": "all_rotations",
                   "rivals": "builder", "board_base": 72000000},
        "ext3": {"engine": "pinned Catanatron", "players": 3, "boards": 34, "seats": "all",
                 "rivals": "value", "seed_base": 760000000},
        "ext4": {"engine": "pinned Catanatron", "players": 4, "boards": 25, "seats": "all",
                 "rivals": "value", "seed_base": 761000000},
    },
    "local_rules": {"scenario": "base", "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000,
                    "target_vp": "scenario (10)", "policy_seed": "seed*1009+seat (headless)",
                    "seeds": "experiments._derive(board_base + generation, 'board|i' / 'dice|i|0')"},
    "external_rules": "benchmark_player_counts.make_game: board Random(seed), game seed+1e8, 500 turns/5000 decisions",
    "validation": {"local3": [73000000, 100], "local4": [74000000, 80], "ext3": [765000000, 68],
                   "ext4": [766000000, 50]},
    "holdout": {"framework_boards_seed": {"3p": 20261063, "4p": 20261064},
                "external_value3": [770000000, 150], "external_value4": [771000000, 100],
                "external_alphabeta3": [772000000, 80]},
}
ARMS = ("fixed", "phased")


# ---------- parameters ----------

def weights_of(x):
    x = np.clip(np.asarray(x, dtype=float), -3, 3)
    return {k: DEFAULT_WEIGHTS[k] * math.exp(v) for k, v in zip(WEIGHT_NAMES, x)}


def decode(arm, x):
    if arm == "fixed":
        return {"early": weights_of(x), "late": None}
    return {"early": weights_of(x[:10]), "late": weights_of(x[10:])}


def prior_x(n):
    w = json.loads((TREE / f"src/catan_engine/builder_weights/prior-{n}p-20261005.json").read_text())["weights"]
    return [math.log(w[k] / DEFAULT_WEIGHTS[k]) for k in WEIGHT_NAMES]


# ---------- tasks ----------

def panel_tasks(panel, base, boards):
    spec = PROTOCOL["panels"][panel]
    n = spec["players"]
    tasks = []
    if panel.startswith("local"):
        used_b, used_d = set(), set()
        for i in range(boards):
            board_seed = _derive(base, f"board|{i}", used_b)
            seed = _derive(base, f"dice|{i}|0", used_d)
            tasks += [{"panel": panel, "players": n, "board": i, "board_seed": board_seed, "seed": seed,
                       "seat": r} for r in range(n)]
    else:
        tasks += [{"panel": panel, "players": n, "board": i, "seed": base + i, "seat": s}
                  for i in range(boards) for s in range(n)]
    return tasks


def training_tasks(generation):
    out = []
    for panel, spec in PROTOCOL["panels"].items():
        base = spec.get("board_base", spec.get("seed_base"))
        base = base + generation if panel.startswith("local") else base + generation * 1000
        out += panel_tasks(panel, base, spec["boards"])
    return out


def validation_tasks():
    return [t for panel, (base, boards) in PROTOCOL["validation"].items() for t in panel_tasks(panel, base, boards)]


def seed_sets():
    """Every board/game seed used for training (12 generations reserved) and validation, by engine."""
    local, ext = set(), set()
    for tasks in [training_tasks(g) for g in range(12)] + [validation_tasks()]:
        for t in tasks:
            if t["panel"].startswith("local"):
                local |= {t["board_seed"], t["seed"]}
            else:
                ext.add(t["seed"])
    return local, ext


def holdout_seed_sets():
    local, used = set(), set()
    for key in ("3p", "4p"):
        base = PROTOCOL["holdout"]["framework_boards_seed"][key]
        for i in range(1000):
            local.add(_derive(base, f"board|{i}", used))
            local.add(_derive(base, f"dice|{i}|0", used))
    ext = {b + i for k, (b, n) in PROTOCOL["holdout"].items() if k.startswith("external") for i in range(n)}
    return local, ext


def check_disjoint():
    local, ext = seed_sets()
    hl, he = holdout_seed_sets()
    assert not local & hl, "local training/validation seeds overlap the holdout"
    assert not ext & he, "external training/validation seeds overlap the holdout"
    # Catanatron game seeds are board seed + 1e8; make sure those never collide with a board seed either.
    assert not {s + 100000000 for s in ext} & he and not ext & {s + 100000000 for s in he}
    return {"local_train_validation": len(local), "external_train_validation": len(ext),
            "local_holdout_reserved": len(hl), "external_holdout": len(he)}


# ---------- playing ----------

def job_id(task, cand, verify=False):
    """Content address of one game: the full task, the candidate's exact weights and the verify mode."""
    key = {"task": task, "early": cand["early"], "late": cand["late"], "verify": verify}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]


def play_local(job):
    """One game in this engine; mirrors headless.play_game seeding (policy seed = seed*1009+seat)."""
    from collections import Counter
    from catan_engine import headless
    from catan_engine.builder import builder_factory
    from catan_engine.builder_params import ParamBuildPolicy
    task, cand = job
    n, focal, seed = task["players"], task["seat"], task["seed"]
    started = time.perf_counter()
    actions, ends, discards = Counter(), [], 0
    try:
        env = headless.make_env("base", n, domestic_trade=True, max_steps=5000, turn_rule="paired",
                                board_seed=task["board_seed"])
        obs = env.reset(seed=seed)
        agents = [ParamBuildPolicy(seed * 1009 + s, cand["early"], cand["late"]) if s == focal
                  else builder_factory(seed * 1009 + s) for s in range(n)]
        while env.actor is not None:
            actor = env.actor
            action = agents[actor].choose_action(obs)
            if actor == focal:
                actions[action["type"]] += 1
                if action["type"] == "end_turn":
                    ends.append(sum(obs["view"]["you"]["resources"].values()))
                if action["type"] == "discard":
                    discards += sum(action["resources"].values())
            obs = env.step(actor, action)["observation"]
        game = env.game
        outcome = "completed" if env.terminated else "truncated"
        winner = game.winner
        scores = [game._score(i, reveal_vp=True) for i in range(n)]
        turns, error = game.turn, None
    except Exception as exc:  # recorded, counted as a non-win
        outcome, winner, scores, turns, error = "error", None, None, None, f"{type(exc).__name__}: {exc}"[:300]
    return {"job": job_id(task, cand), **{k: task[k] for k in ("panel", "players", "board", "seed", "seat")},
            "board_seed": task["board_seed"], "outcome": outcome, "won": winner == focal, "winner": winner,
            "scores": scores, "turns": turns, "actions": dict(actions), "discard_cards": discards,
            "mean_end_hand": sum(ends) / len(ends) if ends else None, "error": error,
            "seconds": round(time.perf_counter() - started, 3)}


def run_local(jobs, workers, partial):
    """Rows for ``jobs`` in order; a cached row is reused only for the identical job (content address)."""
    ids = [job_id(t, c) for t, c in jobs]
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row["job"]] = row
    todo, queued = [], set()
    for job, key in zip(jobs, ids):
        if key not in done and key not in queued:
            queued.add(key)
            todo.append(job)
    if todo:
        os.environ["PYTHONHASHSEED"] = "0"
        with partial.open("a") as sink, ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for k, row in enumerate(pool.map(play_local, todo, chunksize=8)):
                done[row["job"]] = row
                sink.write(json.dumps(row) + "\n")
                if k % 200 == 0:
                    sink.flush()
    return [{"cand": cand["index"], **done[key]} for (task, cand), key in zip(jobs, ids)]


def run_external(jobs, workers, stem, verify=False):
    """Rows for ``jobs`` in order from the external engine; the batch file is content-addressed per game."""
    tasks = stem.with_suffix(".tasks.jsonl")
    out = stem.with_suffix(".out.jsonl")
    ids = [job_id(t, c, verify) for t, c in jobs]
    lines = [json.dumps({"id": key, "seed": task["seed"], "count": task["players"], "seat": task["seat"],
                         "opponent": task.get("opponent", "value"), "early": cand["early"], "late": cand["late"]})
             for (task, cand), key in zip(jobs, ids)]
    if out.exists() and [json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()] != ids:
        raise SystemExit(f"{out} holds a different job list; refusing to reuse it (move it away)")
    if not out.exists():
        tasks.write_text("\n".join(lines) + "\n")
        cmd = [str(EXT_PY), str(EXT_SCRIPT), "batch", str(tasks), str(out), "--workers", str(workers)]
        if verify:
            cmd.append("--verify")
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    if len(rows) != len(jobs):
        raise SystemExit(f"{out}: {len(rows)} rows for {len(jobs)} jobs")
    result = []
    for (task, cand), key, row in zip(jobs, ids, rows):
        assert row["id"] == key and row["seed"] == task["seed"] and row["seat"] == task["seat"]
        assert row["count"] == task["players"] and row["verified"] == verify
        result.append({"cand": cand["index"], "job": key,
                       **{k: task[k] for k in ("panel", "players", "board", "seed", "seat")},
                       "outcome": "completed" if row["complete"] else "truncated", **{
                           k: row[k] for k in ("won", "winner", "scores", "turns", "actions", "discard_cards",
                                               "mean_end_hand", "trace_sha256", "seconds")}})
    return result


def evaluate(candidates, tasks, workers, stem):
    local = [(t, c) for c in candidates for t in tasks if t["panel"].startswith("local")]
    ext = [(t, c) for c in candidates for t in tasks if t["panel"].startswith("ext")]
    started = time.time()
    rows = run_local(local, workers, stem.with_suffix(".local.partial.jsonl"))
    mid = time.time()
    rows += run_external(ext, workers, stem.with_suffix(".ext"))
    print(json.dumps({"stem": stem.name, "local_games": len(local), "local_s": round(mid - started),
                      "external_games": len(ext), "external_s": round(time.time() - mid)}), flush=True)
    return rows


def fitness(rows, candidates):
    out = []
    for cand in candidates:
        panels = {}
        for panel in sorted({r["panel"] for r in rows}):
            mine = [r for r in rows if r["cand"] == cand["index"] and r["panel"] == panel]
            n = mine[0]["players"]
            panels[panel] = {"games": len(mine), "wins": sum(r["won"] for r in mine),
                             "excess": sum(r["won"] for r in mine) / len(mine) - 1 / n,
                             "unfinished": sum(r["outcome"] != "completed" for r in mine)}
        out.append({"index": cand["index"], "fitness": float(np.mean([p["excess"] for p in panels.values()])),
                    "panels": panels})
    return out


# ---------- persistence ----------

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def register():
    path = OUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(PROTOCOL)):
            raise SystemExit("protocol changed since registration; refusing")
    else:
        write_json(path, PROTOCOL)


def load_es(arm):
    gens = sorted((OUT / arm).glob("gen-[0-9][0-9].json"))
    if gens:
        return CMAES.from_state(json.loads(gens[-1].read_text())["cma_after"]), len(gens)
    n = PROTOCOL["arms"][arm]
    o = PROTOCOL["optimizer"]
    return CMAES(np.zeros(n), o["sigma0"], o["lambda"], seed=o["seed"][arm]), 0


def train_generation(arm, workers):
    es, g = load_es(arm)
    folder = OUT / arm
    pending = folder / f"gen-{g:02d}.pending.json"
    if pending.exists():
        state = json.loads(pending.read_text())
        points = [np.array(p) for p in state["points"]]
    else:
        inject = []
        if g == 0:
            for n in (3, 4):
                x = prior_x(n)
                inject.append(x if arm == "fixed" else x + x)
        before = es.state()
        points = es.ask(inject)
        state = {"cma_before": before, "points": [p.tolist() for p in points], "injected": len(inject)}
        write_json(pending, state)
    candidates = [{"index": i, "kind": "injected" if i < state["injected"] else "sample", "x": list(p),
                   **decode(arm, p)} for i, p in enumerate(points)]
    center = np.array(state["cma_before"]["mean"])
    candidates.append({"index": len(points), "kind": "center", "x": center.tolist(), **decode(arm, center)})
    tasks = training_tasks(g)
    rows = evaluate(candidates, tasks, workers, folder / f"gen-{g:02d}")
    scores = fitness(rows, candidates)
    # Rebuild the optimizer exactly as it was after ask() (its RNG advanced by the samples).
    es = CMAES.from_state(state["cma_before"])
    es.ask([np.array(points[i]) for i in range(state["injected"])])
    es.tell(points, [s["fitness"] for s in scores[:len(points)]])
    with gzip.open(folder / f"gen-{g:02d}-rows.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    record = {"arm": arm, "generation": g, "cma_before": state["cma_before"], "cma_after": es.state(),
              "candidates": candidates, "fitness": scores, "tasks": tasks,
              "rows_file": f"gen-{g:02d}-rows.jsonl.gz", "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(folder / f"gen-{g:02d}.json", record)
    pending.unlink()
    for stale in folder.glob(f"gen-{g:02d}.local.partial.jsonl"):
        stale.unlink()
    best = max(scores[:len(points)], key=lambda s: s["fitness"])
    print(json.dumps({"arm": arm, "generation": g, "center": round(scores[-1]["fitness"], 4),
                      "best": round(best["fitness"], 4), "best_index": best["index"],
                      "mean_pop": round(float(np.mean([s["fitness"] for s in scores[:-1]])), 4),
                      "sigma_after": round(es.sigma, 4)}), flush=True)


def train(generations, workers):
    register()
    print(json.dumps({"seed_check": check_disjoint()}), flush=True)
    for g in range(generations):
        for arm in ARMS:
            _, done = load_es(arm)
            if done <= g:
                train_generation(arm, workers)


def status():
    for arm in ARMS:
        for path in sorted((OUT / arm).glob("gen-[0-9][0-9].json")):
            r = json.loads(path.read_text())
            fit = [s["fitness"] for s in r["fitness"]]
            print(arm, r["generation"], "center", round(fit[-1], 4), "best", round(max(fit[:-1]), 4),
                  "pop mean", round(float(np.mean(fit[:-1])), 4), "sigma", round(r["cma_after"]["sigma"], 3))


# ---------- validation and external holdout ----------

def finalists():
    """Per arm: the final CMA mean and the best evaluated center (by training fitness)."""
    out = []
    for arm in ARMS:
        gens = [json.loads(p.read_text()) for p in sorted((OUT / arm).glob("gen-[0-9][0-9].json"))]
        final = np.array(gens[-1]["cma_after"]["mean"])
        out.append({"label": f"{arm}-final-mean", "arm": arm, "x": final.tolist(), **decode(arm, final)})
        centers = [(g["fitness"][-1]["fitness"], g["generation"], g["candidates"][-1]) for g in gens[1:]]
        if centers:
            fit, gen, cand = max(centers, key=lambda c: c[0])
            out.append({"label": f"{arm}-center-g{gen:02d}", "arm": arm, "x": cand["x"], "train_fitness": fit,
                        "early": cand["early"], "late": cand["late"]})
    return out


def references():
    out = [{"label": "default", "arm": None, "early": dict(DEFAULT_WEIGHTS), "late": None}]
    for n in (3, 4):
        w = json.loads((TREE / f"src/catan_engine/builder_weights/prior-{n}p-20261005.json").read_text())["weights"]
        out.append({"label": f"prior-{n}p", "arm": None, "early": w, "late": None})
    return out


def validate(workers):
    register()
    (OUT / "validation").mkdir(parents=True, exist_ok=True)
    candidates = [{**c, "index": i} for i, c in enumerate(references() + finalists())]
    rows = evaluate(candidates, validation_tasks(), workers, OUT / "validation" / "validation")
    scores = fitness(rows, candidates)
    with gzip.open(OUT / "validation" / "rows.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    write_json(OUT / "validation" / "validation.json", {"candidates": candidates, "fitness": scores})
    for c, s in zip(candidates, scores):
        print(c["label"], round(s["fitness"], 4), {k: round(v["excess"], 3) for k, v in s["panels"].items()})


def _tree_digest(folder):
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*.py")):
        h.update(str(f.relative_to(folder)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def external_holdout(workers, manifest_path, opponents=("value", "alphabeta")):
    """Focal policies of a committed manifest vs ValueFunction (3p, 4p) and AlphaBeta (3p), sealed.

    Refuses unless src/, scripts/ and the manifest are committed and clean, and every weight
    file matches its sha256; a seal (manifest + commit + adapter hashes) is written before the
    first game and a later invocation must match it exactly (resume only).
    """
    register()
    from catan_engine.builder_params import load_weights, WEIGHTS_DIR
    manifest_path = Path(manifest_path).resolve()
    rel = str(manifest_path.relative_to(TREE))
    dirty = subprocess.run(["git", "-C", str(TREE), "status", "--porcelain", "--", "src", "scripts", rel],
                           capture_output=True, text=True, check=True).stdout.strip()
    tracked = subprocess.run(["git", "-C", str(TREE), "ls-files", "--error-unmatch", rel], capture_output=True)
    if dirty or tracked.returncode:
        raise SystemExit(f"commit src/, scripts/ and {rel} first:\n{dirty}")
    manifest = json.loads(manifest_path.read_text())
    candidates = []
    for i, focal in enumerate(manifest["focals"]):
        if focal["file"] == "stock":
            early, late = None, None  # the adapter's own BuildPolicy
        else:
            path = WEIGHTS_DIR / focal["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != focal["sha256"]:
                raise SystemExit(f"{path} does not match the manifest sha256")
            data = load_weights(path)
            early, late = data["early"], data["late"]
        candidates.append({"index": i, "label": focal["label"], "file": focal["file"], "early": early, "late": late})
    ext = TREE / "work/external-benchmark-20261005"
    seal = {"manifest": manifest, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True,
                                         text=True, check=True).stdout.strip(),
            "scripts_sha256": {n: hashlib.sha256((TREE / "scripts" / "training" / n).read_bytes()).hexdigest() for n in
                               ("benchmark_external_catan.py", "benchmark_player_counts.py",
                                "builder_tuning_external.py", "tune_builder_cma.py")},
            "frozen_source_digest": _tree_digest(ext / "source/src"),
            "upstream_digest": _tree_digest(ext / "upstream/catanatron"),
            "holdout": {k: v for k, v in PROTOCOL["holdout"].items() if k.startswith("external")}}
    folder = OUT / "external-holdout"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "seal.json").exists():
        if json.loads((folder / "seal.json").read_text()) != json.loads(json.dumps(seal)):
            raise SystemExit("external holdout already sealed with a different manifest/code; refusing")
    else:
        write_json(folder / "seal.json", seal)
    holdout = PROTOCOL["holdout"]
    for group in opponents:  # one sealed batch per opponent family, run in the given order
        tasks = []
        for key, opponent, n in (("external_value3", "value", 3), ("external_value4", "value", 4),
                                 ("external_alphabeta3", "alphabeta", 3)):
            if opponent != group:
                continue
            base, boards = holdout[key]
            tasks += [{"panel": key, "players": n, "board": i, "seed": base + i, "seat": s, "opponent": opponent}
                      for i in range(boards) for s in range(n)]
        jobs = [(t, c) for c in candidates for t in tasks]
        rows = run_external(jobs, workers, folder / f"holdout-{group}", verify=True)
        write_json(folder / f"holdout-{group}.json", {
            "candidates": candidates, "tasks": len(tasks), "games": len(rows),
            "seal_sha256": hashlib.sha256((folder / "seal.json").read_bytes()).hexdigest()})
        with gzip.open(folder / f"rows-{group}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(json.dumps({"opponent": group, "games": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "validate", "external-holdout", "status", "check-seeds"])
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--opponents", nargs="+", choices=["value", "alphabeta"], default=["value", "alphabeta"])
    parser.add_argument("--manifest", default="experiments/builder-tuning-external-holdout.json",
                        help="external-holdout: committed manifest of focal policies")
    args = parser.parse_args()
    if args.command == "train":
        train(args.generations, args.workers)
    elif args.command == "validate":
        validate(args.workers)
    elif args.command == "external-holdout":
        external_holdout(args.workers, args.manifest, tuple(args.opponents))
    elif args.command == "check-seeds":
        print(check_disjoint())
    else:
        status()


if __name__ == "__main__":
    main()
