"""Seafarers map study rung L1: CMA-ES tuning of seafarers_marginal's shared weights and gold multiplier.

Research only; never changes playable defaults. Protocol (registered in
``<out>/protocol.json`` before the first game, refused if it changes):

* L0 is ``expansion_builder:seafarers_marginal`` (models/builder-seafarers.json,
  route_policy='marginal', gold multiplier 1.4). Parameters x in R^9: log
  multipliers of the 8 L0 weights and of the gold multiplier,
  weight = L0 * exp(clip(x, -3, 3)), gold = 1.4 * exp(clip(x9, -3, 3)).
* Optimizer: CMA-ES (scripts/builder_cma.py), mean0 = 0 (L0), sigma0 0.5,
  lambda 12. The CMA mean is evaluated each generation as an extra,
  non-updating "center" candidate.
* Fitness: mean over five 4-player map panels (New Shores and Four Islands on
  seeded random boards; Through the Desert, Fog Islands, Oceania on the
  shipped layout, the game seed shuffling fog) of the candidate's win-rate
  excess over 25%, the candidate in one seat and L0 in the other three, every
  seat. Truncated or errored games are non-wins and are counted.
* Common random numbers: every candidate of a generation plays the same
  boards/seeds; boards are fresh each generation.
* Seeds: training (generations reserved up to ``max_generations``),
  validation and the holdout specs are disjoint from each other and from the
  milestone-1 specs (checked before any game).

    train [--generations G] [--workers W]   resumable after every generation
    validate [--workers W]                  top candidates + final mean + L0 on fresh seeds
    freeze                                  validation finalist -> models/builder-seafarers-l1.json
    status
    check-seeds
    pooled RUN_DIR...                       holdout bar: per-map and pooled excess of seafarers_l1, 95% CI

``--out DIR`` moves the run directory and ``--panel-boards N`` /
``--validation-boards N`` change the registered protocol (smoke runs only).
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
from catan_engine.expansion_builder import DEFAULT_WEIGHTS, GOLD_MULTIPLIER, SEAFARERS_MODEL  # noqa: E402
from catan_engine.experiments import _derive  # noqa: E402

DEFAULT_OUT = TREE.parents[1] / "seafarers-l1-20261018"  # work/seafarers-l1-20261018 beside this worktree
MODEL_OUT = TREE / "src/catan_engine/models/builder-seafarers-l1.json"
WEIGHT_NAMES = tuple(DEFAULT_WEIGHTS)  # production, settlement, city, route, defense, improvement, card, island
PARAM_NAMES = WEIGHT_NAMES + ("gold_multiplier",)
L0_WEIGHTS = json.loads(SEAFARERS_MODEL.read_text())["weights"]
assert set(L0_WEIGHTS) == set(WEIGHT_NAMES)
L0_POLICY = "catan_engine.expansion_builder:seafarers_marginal"
# map key -> (scenario, random boards, training base, validation base, milestone-1 spec, holdout spec)
MAPS = {
    "ns": ("new-shores", True, 81100000, 82100000, "seafarers-maps-ns4p", "seafarers-l1-ns4p"),
    "fi": ("four-islands", True, 81200000, 82200000, "seafarers-maps-fi4p", "seafarers-l1-fi4p"),
    "td": ("through-the-desert", False, 81300000, 82300000, "seafarers-maps-td4p", "seafarers-l1-td4p"),
    "fog": ("fog-islands", False, 81400000, 82400000, "seafarers-maps-fog4p", "seafarers-l1-fog4p"),
    "oc": ("oceania", False, 81500000, 82500000, "seafarers-maps-oc4p", "seafarers-l1-oc4p"),
}
PLAYERS = 4


def code_fingerprint():
    """sha256 of what decides games and selection: every .py under src/catan_engine, the L0 checkpoint,
    scripts/builder_cma.py and this script's game/selection functions (the frozen L1 json is excluded)."""
    import inspect
    h = hashlib.sha256()
    package = TREE / "src/catan_engine"
    files = sorted(package.rglob("*.py")) + [SEAFARERS_MODEL, TREE / "scripts/training/builder_cma.py"]
    for f in files:
        h.update(str(f.relative_to(TREE)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    for fn in (decode, panel_tasks, training_tasks, validation_tasks, job_id, play, fitness, load_es,
               train_generation, validation_candidates):
        h.update(fn.__name__.encode() + b"\0" + inspect.getsource(fn).encode())
    return h.hexdigest()


def build_protocol(panel_boards=4, validation_boards=20):
    return {
        "code_sha256": code_fingerprint(),
        "version": 1,
        "study": "seafarers-maps rung L1: shared tuned weights + gold multiplier",
        "l0": {"policy": L0_POLICY, "weights": L0_WEIGHTS, "gold_multiplier": GOLD_MULTIPLIER,
               "route_policy": "marginal"},
        "parameterization": "x in R^9 (8 weights in L0 order, then gold); weight = L0 * exp(clip(x,-3,3)); "
                            "gold = 1.4 * exp(clip(x9,-3,3))",
        "param_names": list(PARAM_NAMES),
        "optimizer": {"method": "CMA-ES (Hansen 2016 defaults, maximize)", "sigma0": 0.5, "lambda": 12,
                      "mean0": "zeros (L0)", "seed": 1018,
                      "center": "CMA mean evaluated each generation, not used in the update"},
        "fitness": "mean over the 5 maps of (focal wins / games - 1/4); truncated/errored games are non-wins",
        "maps": {k: {"scenario": m[0], "boards": "random" if m[1] else "scenario", "train_base": m[2],
                     "validation_base": m[3]} for k, m in MAPS.items()},
        "panel_boards": panel_boards,
        "seating": "focal in each of the 4 seats, L0 elsewhere",
        "rules": {"players": PLAYERS, "cities_knights": False, "target_vp": "scenario", "domestic_trade": True,
                  "turn_rule": "paired", "max_steps": 5000, "policy_seed": "seed*1009+seat (headless)",
                  "seeds": "experiments._derive(train_base + generation | validation_base, 'board|i' / 'dice|i|0')"},
        "max_generations": 40,
        "validation": {"boards": validation_boards, "top_k": 4,
                       "candidates": "top_k distinct candidates by training fitness over all generations, "
                                     "the final CMA mean, and L0",
                       "pick": "highest mean per-map excess (equal map weight)"},
        "holdout_specs": {k: m[5] for k, m in MAPS.items()},
    }


# ---------- parameters ----------

def decode(x):
    """Actual weights and gold multiplier of a parameter vector."""
    x = np.clip(np.asarray(x, dtype=float), -3, 3)
    if x.shape != (len(PARAM_NAMES),):
        raise ValueError(f"expected {len(PARAM_NAMES)} parameters")
    return {"weights": {k: L0_WEIGHTS[k] * math.exp(v) for k, v in zip(WEIGHT_NAMES, x[:8])},
            "gold_multiplier": GOLD_MULTIPLIER * math.exp(x[8])}


def encode(weights, gold_multiplier):
    return [math.log(weights[k] / L0_WEIGHTS[k]) for k in WEIGHT_NAMES] + [math.log(gold_multiplier / GOLD_MULTIPLIER)]


# ---------- seeds ----------

def panel_tasks(map_key, base, boards):
    scenario, random_boards = MAPS[map_key][:2]
    used_b, used_d, tasks = set(), set(), []
    for i in range(boards):
        board_seed = _derive(base, f"board|{i}", used_b) if random_boards else None
        seed = _derive(base, f"dice|{i}|0", used_d)
        tasks += [{"map": map_key, "scenario": scenario, "board": i, "board_seed": board_seed, "seed": seed,
                   "seat": s} for s in range(PLAYERS)]
    return tasks


def training_tasks(protocol, generation):
    return [t for k in MAPS for t in panel_tasks(k, protocol["maps"][k]["train_base"] + generation,
                                                 protocol["panel_boards"])]


def validation_tasks(protocol):
    return [t for k in MAPS for t in panel_tasks(k, protocol["maps"][k]["validation_base"],
                                                 protocol["validation"]["boards"])]


def spec_seeds(name):
    """(board seeds, game seeds) of a committed experiment spec, derived as experiments.expand does."""
    spec = json.loads((TREE / "experiments/specs" / f"{name}.json").read_text())
    base, count = spec["boards"]["seed"], spec["boards"]["count"]
    used_b, used_d = set(), set()
    boards = {_derive(base, f"board|{i}", used_b) for i in range(count)} if spec["boards"]["mode"] == "random" else set()
    games = {_derive(base, f"dice|{i}|{d}", used_d) for i in range(count) for d in range(spec["dice_per_board"])}
    return boards | games


def check_disjoint(protocol):
    """Every seed of training (all reserved generations), validation, holdout and milestone 1 is distinct."""
    def seeds(tasks):
        return {t["seed"] for t in tasks} | {t["board_seed"] for t in tasks if t["board_seed"] is not None}
    sets = {"train": set(), "validation": seeds(validation_tasks(protocol)), "holdout": set(), "milestone1": set()}
    for g in range(protocol["max_generations"]):
        sets["train"] |= seeds(training_tasks(protocol, g))
    for m in MAPS.values():
        sets["milestone1"] |= spec_seeds(m[4])
        if (TREE / "experiments/specs" / f"{m[5]}.json").exists():
            sets["holdout"] |= spec_seeds(m[5])
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sets[a] & sets[b]
            assert not overlap, f"{a} and {b} seeds overlap: {sorted(overlap)[:3]}"
    return {k: len(v) for k, v in sets.items()}


# ---------- playing ----------

def job_id(task, cand):
    """Content address of one game: the full task and the candidate's exact weights and gold multiplier."""
    key = {"task": task, "weights": cand["weights"], "gold_multiplier": cand["gold_multiplier"]}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]


def play(job):
    """One game: the candidate in ``task['seat']``, L0 elsewhere; seeding mirrors headless.play_game."""
    from catan_engine import headless
    from catan_engine.expansion_builder import ExpansionBuilder, seafarers_marginal
    task, cand = job
    focal, seed = task["seat"], task["seed"]
    started = time.perf_counter()
    try:
        env = headless.make_env(task["scenario"], PLAYERS, domestic_trade=True, max_steps=5000, turn_rule="paired",
                                board_seed=task["board_seed"])
        obs = env.reset(seed=seed)
        agents = [ExpansionBuilder(seed * 1009 + s, cand["weights"], route_policy="marginal",
                                   gold_multiplier=cand["gold_multiplier"]) if s == focal
                  else seafarers_marginal(seed * 1009 + s) for s in range(PLAYERS)]
        while env.actor is not None:
            actor = env.actor
            obs = env.step(actor, agents[actor].choose_action(obs))["observation"]
        if env.failed is not None:
            raise RuntimeError(f"env failed: {env.failed}")
        game = env.game
        outcome = "completed" if env.terminated else "truncated"
        winner, turns, error = game.winner, game.turn, None
        scores = [game._score(i, reveal_vp=True) for i in range(PLAYERS)]
    except Exception as exc:  # recorded, counted as a non-win
        outcome, winner, scores, turns, error = "error", None, None, None, f"{type(exc).__name__}: {exc}"[:300]
    return {"job": job_id(task, cand), **{k: task[k] for k in ("map", "board", "board_seed", "seed", "seat")},
            "outcome": outcome, "won": outcome == "completed" and winner == focal, "winner": winner,
            "scores": scores, "turns": turns, "error": error, "seconds": round(time.perf_counter() - started, 3)}


def run_jobs(jobs, workers, partial, play_fn=play):
    """Rows for ``jobs`` in order; a cached row (``partial``) is reused only for the identical job."""
    ids = [job_id(t, c) for t, c in jobs]
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line from an interrupted run
            done[row["job"]] = row
    todo, queued = [], set()
    for job, key in zip(jobs, ids):
        if key not in done and key not in queued:
            queued.add(key)
            todo.append(job)
    started = time.time()
    if todo:
        os.environ["PYTHONHASHSEED"] = "0"
        partial.parent.mkdir(parents=True, exist_ok=True)
        # Real games always run in spawned workers: PYTHONHASHSEED only reaches a fresh interpreter, and the
        # Builder iterates sets. Only an injected (test) play_fn may run in-process.
        in_process = workers <= 1 and play_fn is not play
        with partial.open("a") as sink:
            if in_process:
                results = map(play_fn, todo)
            else:
                pool = ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn"))
                results = pool.map(play_fn, todo, chunksize=4)
            try:
                for row in results:
                    done[row["job"]] = row
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
            finally:
                if not in_process:
                    pool.shutdown()
    played = {"games": len(todo), "seconds": round(time.time() - started, 1)}
    return [{"cand": cand["index"], **done[key]} for (task, cand), key in zip(jobs, ids)], played


def fitness(rows, candidates):
    out = []
    for cand in candidates:
        maps = {}
        for k in MAPS:
            mine = [r for r in rows if r["cand"] == cand["index"] and r["map"] == k]
            if not mine:
                continue
            wins = sum(r["won"] for r in mine)
            maps[k] = {"games": len(mine), "wins": wins, "excess": wins / len(mine) - 1 / PLAYERS,
                       "truncated": sum(r["outcome"] == "truncated" for r in mine),
                       "errors": sum(r["outcome"] == "error" for r in mine)}
        out.append({"index": cand["index"], "fitness": float(np.mean([m["excess"] for m in maps.values()])),
                    "maps": maps})
    return out


# ---------- persistence ----------

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def register(out, protocol):
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
            raise SystemExit(f"{path}: protocol changed since registration; refusing")
    else:
        write_json(path, protocol)
    return json.loads(path.read_text())


def generations(out):
    return sorted((out / "train").glob("gen-[0-9][0-9].json"))


def load_es(out, protocol):
    gens = generations(out)
    if gens:
        return CMAES.from_state(json.loads(gens[-1].read_text())["cma_after"]), len(gens)
    o = protocol["optimizer"]
    return CMAES(np.zeros(len(PARAM_NAMES)), o["sigma0"], o["lambda"], seed=o["seed"]), 0


def train_generation(out, protocol, workers, play_fn=play):
    es, g = load_es(out, protocol)
    if g >= protocol["max_generations"]:
        raise SystemExit(f"max_generations {protocol['max_generations']} reached (seeds reserved only that far)")
    folder = out / "train"
    pending = folder / f"gen-{g:02d}.pending.json"
    if pending.exists():
        state = json.loads(pending.read_text())
    else:
        before = es.state()
        state = {"cma_before": before, "points": [p.tolist() for p in es.ask()]}
        write_json(pending, state)
    points = [np.array(p) for p in state["points"]]
    center = np.array(state["cma_before"]["mean"])
    candidates = [{"index": i, "kind": "sample", "x": p.tolist(), **decode(p)} for i, p in enumerate(points)]
    candidates.append({"index": len(points), "kind": "center", "x": center.tolist(), **decode(center)})
    tasks = training_tasks(protocol, g)
    rows, played = run_jobs([(t, c) for c in candidates for t in tasks], workers,
                            folder / f"gen-{g:02d}.partial.jsonl", play_fn)
    scores = fitness(rows, candidates)
    # Rebuild the optimizer exactly as it was after ask() (its RNG advanced by the samples).
    es = CMAES.from_state(state["cma_before"])
    es.ask()
    es.tell(points, [s["fitness"] for s in scores[:len(points)]])
    with gzip.open(folder / f"gen-{g:02d}-rows.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    best = max(scores[:len(points)], key=lambda s: s["fitness"])
    summary = {"generation": g, "center": {**decode(center), "fitness": scores[-1]["fitness"],
                                           "map_excess": {k: m["excess"] for k, m in scores[-1]["maps"].items()}},
               "best_fitness": best["fitness"], "best_index": best["index"],
               "pop_mean": float(np.mean([s["fitness"] for s in scores[:-1]])),
               "sigma_after": es.sigma, "games": len(rows), "played": played,
               "games_per_second": round(played["games"] / played["seconds"], 3) if played["seconds"] else None,
               "unfinished": sum(r["outcome"] != "completed" for r in rows)}
    record = {"generation": g, "cma_before": state["cma_before"], "cma_after": es.state(),
              "candidates": candidates, "fitness": scores, "tasks": tasks, "summary": summary,
              "rows_file": f"gen-{g:02d}-rows.jsonl.gz", "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(folder / f"gen-{g:02d}.json", record)
    pending.unlink()
    (folder / f"gen-{g:02d}.partial.jsonl").unlink(missing_ok=True)
    with (out / "progress.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps({k: summary[k] for k in ("generation", "best_fitness", "pop_mean", "sigma_after",
                                              "games_per_second", "unfinished")}
                     | {"center_fitness": round(summary["center"]["fitness"], 4)}), flush=True)
    return summary


def train(out, protocol, generations_wanted, workers, play_fn=play):
    protocol = register(out, protocol)
    print(json.dumps({"seed_check": check_disjoint(protocol)}), flush=True)
    while load_es(out, protocol)[1] < generations_wanted:
        train_generation(out, protocol, workers, play_fn)


def status(out):
    for path in generations(out):
        s = json.loads(path.read_text())["summary"]
        c = s["center"]
        print(f"g{s['generation']:02d} center {c['fitness']:+.4f} best {s['best_fitness']:+.4f} "
              f"pop {s['pop_mean']:+.4f} sigma {s['sigma_after']:.3f} {s['games_per_second']} g/s "
              f"unfinished {s['unfinished']} | gold {c['gold_multiplier']:.2f} "
              + " ".join(f"{k[:4]} {v:.2f}" for k, v in c["weights"].items())
              + " | " + " ".join(f"{k} {v:+.3f}" for k, v in c["map_excess"].items()))


# ---------- validation and freeze ----------

def validation_candidates(out, top_k):
    gens = [json.loads(p.read_text()) for p in generations(out)]
    if not gens:
        raise SystemExit("no training generations yet")
    scored = sorted(((s["fitness"], g["generation"], c) for g in gens for c, s in zip(g["candidates"], g["fitness"])),
                    key=lambda t: (-t[0], t[1], t[2]["index"]))
    final = gens[-1]["cma_after"]["mean"]
    l0 = [0.0] * len(PARAM_NAMES)
    out_list, seen = [], {json.dumps(l0), json.dumps(final)}  # both are added below in any case
    for fit, gen, cand in scored:
        key = json.dumps(cand["x"])
        if key in seen:
            continue
        seen.add(key)
        out_list.append({"label": f"g{gen:02d}-{cand['kind']}{cand['index']}", "x": cand["x"],
                         "train_fitness": fit, **decode(cand["x"])})
        if len(out_list) == top_k:
            break
    out_list.append({"label": f"final-mean-g{len(gens):02d}", "x": final, "train_fitness": None, **decode(final)})
    out_list.append({"label": "L0", "x": l0, "train_fitness": None, **decode(l0)})
    return out_list


def training_state(out):
    """Generations done and sha256 of the last generation record: what a validation was selected from."""
    gens = generations(out)
    return {"generations": len(gens), "last_sha256": hashlib.sha256(gens[-1].read_bytes()).hexdigest() if gens else None}


def validate(out, protocol, workers, play_fn=play):
    protocol = register(out, protocol)
    check_disjoint(protocol)
    candidates = [{**c, "index": i} for i, c in enumerate(validation_candidates(out, protocol["validation"]["top_k"]))]
    rows, played = run_jobs([(t, c) for c in candidates for t in validation_tasks(protocol)], workers,
                            out / "validation" / "partial.jsonl", play_fn)
    scores = fitness(rows, candidates)
    with gzip.open(out / "validation" / "rows.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    pick = max(range(len(candidates)), key=lambda i: (scores[i]["fitness"], -i))
    write_json(out / "validation" / "validation.json",
               {"candidates": candidates, "fitness": scores, "played": played, "training_state": training_state(out),
                "finalist": candidates[pick]["label"],
                "finalist_index": pick, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    for c, s in zip(candidates, scores):
        print(f"{c['label']:<22} {s['fitness']:+.4f} " + " ".join(f"{k} {m['excess']:+.3f}" for k, m in s["maps"].items()))
    print("finalist:", candidates[pick]["label"])
    return candidates[pick]


def freeze(out, model_path=MODEL_OUT):
    validation = json.loads((out / "validation" / "validation.json").read_text())
    if validation.get("training_state") != training_state(out):
        raise SystemExit("validation.json was selected from a different training state; run validate again")
    final = validation["candidates"][validation["finalist_index"]]
    fit = validation["fitness"][validation["finalist_index"]]
    commit = subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    write_json(model_path, {
        "version": 1, "weights": final["weights"], "gold_multiplier": final["gold_multiplier"],
        "training_seed": json.loads((out / "protocol.json").read_text())["optimizer"]["seed"],
        "training_run": out.name,
        "scope": "4-player Seafarers, shared over New Shores, Four Islands, Through the Desert, Fog Islands, "
                 "Oceania; route_policy='marginal'; validation finalist, not promoted",
        "provenance": {"label": final["label"], "x": final["x"], "train_fitness": final["train_fitness"],
                       "validation_fitness": fit["fitness"],
                       "validation_map_excess": {k: m["excess"] for k, m in fit["maps"].items()},
                       "protocol_sha256": hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
                       "training_state": validation["training_state"],
                       "code_commit": commit, "script": "scripts/training/tune_seafarers_cma.py"}})
    print(f"froze {final['label']} -> {model_path}")


def pooled(directories, focal="catan_engine.expansion_builder:seafarers_l1", draws=2000, seed=20261018):
    """Holdout bar: the focal's win-rate excess per map and pooled (equal map weight) with a 95% interval from a
    board bootstrap stratified by map. Like the framework's win_rate_excess, truncated games are censored
    (counted, not decided); errored games are counted too."""
    import random
    expected = {m[5] for m in MAPS.values()}
    names = []
    for directory in directories:
        directory = Path(directory)
        spec = json.loads((directory / "spec.json").read_text())
        names.append(spec["name"])
        if spec["name"] in expected:
            committed = json.loads((TREE / "experiments/specs" / f"{spec['name']}.json").read_text())
            if spec["provenance"]["spec_as_given"] != committed:
                raise SystemExit(f"{directory}: spec differs from the committed {spec['name']}.json")
        if (directory / "games.partial.jsonl").exists():
            raise SystemExit(f"{directory}: unfinished run (games.partial.jsonl present)")
    if sorted(names) != sorted(expected):
        raise SystemExit(f"pooled needs exactly the five holdout runs {sorted(expected)}; got {names}")
    per_map, strata = {}, []
    for directory in directories:
        directory = Path(directory)
        tasks = json.loads((directory / "spec.json").read_text())["tasks"]
        with gzip.open(directory / "games.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != tasks or len({r["task_id"] for r in rows}) != tasks:
            raise SystemExit(f"{directory}: {len(rows)} rows for {tasks} tasks")
        decided = [r for r in rows if r["outcome"] == "completed"]
        boards = {}
        for r in decided:
            seats, wins = boards.get(r["board_index"], (0, 0))
            boards[r["board_index"]] = (seats + r["seats"].count(focal), wins + (r["winner_policy"] == focal))
        n_seats = sum(v[0] for v in boards.values())
        if not n_seats:
            raise SystemExit(f"{directory}: no decided games with {focal}")
        players = len(rows[0]["seats"])
        excess = sum(v[1] for v in boards.values()) / n_seats - 1 / players
        per_map[directory.name] = {"games": len(rows), "decided": len(decided),
                                   "truncated": sum(r["outcome"] == "truncated" for r in rows),
                                   "errors": sum(r["outcome"] == "error" for r in rows), "excess": excess}
        strata.append((list(boards.values()), 1 / players))
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        values = []
        for boards, fair in strata:
            drawn = rng.choices(boards, k=len(boards))
            values.append(sum(w for _, w in drawn) / sum(n for n, _ in drawn) - fair)
        samples.append(sum(values) / len(values))
    samples.sort()
    point = sum(m["excess"] for m in per_map.values()) / len(per_map)
    ci = [samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]]
    result = {"focal": focal, "maps": per_map, "pooled_excess": point, "ci95": ci, "draws": draws, "seed": seed,
              "bar_met": ci[0] > 0}
    print(json.dumps(result, indent=1))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "validate", "freeze", "status", "check-seeds", "pooled"])
    parser.add_argument("runs", nargs="*", type=Path, help="pooled: the five holdout run directories")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--panel-boards", type=int, default=4, help="protocol value; change only for smoke runs")
    parser.add_argument("--validation-boards", type=int, default=20, help="protocol value; smoke runs only")
    args = parser.parse_args(argv)
    protocol = build_protocol(args.panel_boards, args.validation_boards)
    out = args.out.resolve()
    if args.command == "train":
        train(out, protocol, args.generations, args.workers)
    elif args.command == "validate":
        validate(out, protocol, args.workers)
    elif args.command == "freeze":
        register(out, protocol)
        freeze(out)
    elif args.command == "check-seeds":
        print(check_disjoint(protocol))
    elif args.command == "pooled":
        pooled(args.runs)
    else:
        status(out)


if __name__ == "__main__":
    main()
