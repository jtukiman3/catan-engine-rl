#!/usr/bin/env python3
"""Reproduce the bounded opening-placement learning experiment.

Training and evaluation have disjoint game seeds. Each learner changes just
its first settlement; all continuation policies are frozen weighted random.
No paid services or new packages are used. See --help for a small smoke run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

# Allow the documented source-checkout command without an installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catan_engine.benchmark import source_fingerprints
from catan_engine.headless import make_env
from catan_engine.opening import (FEATURE_NAMES, OpeningPolicy, candidate_features,
                                 expected_gradient, probabilities, production_reward,
                                 score_gradient, train_production, write_model)
from catan_engine.rl import RandomPolicy


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def validate_seed_splits(context_seeds, outcome_episodes, test_seeds):
    ranges = [("proxy training", 1, context_seeds + 1),
              ("evaluation", 50001, 50001 + test_seeds)]
    if outcome_episodes:
        for replicate in (13, 29, 47, 113, 129, 147):
            first = 10000 + replicate * 100
            ranges.append((f"terminal training {replicate}", first, first + outcome_episodes))
    for i, (name, start, stop) in enumerate(ranges):
        for other, other_start, other_stop in ranges[i + 1:]:
            if max(start, other_start) < min(stop, other_stop):
                raise ValueError(f"seed ranges overlap: {name} and {other}")
    if test_seeds % 3:
        raise ValueError("test seeds must be a multiple of three to balance training replicates")


def contexts_for_seeds(seeds, backend):
    contexts, example = [], None
    for seed in seeds:
        env = make_env(backend=backend, domestic_trade=False)
        obs = env.reset(seed=seed)
        bots = [RandomPolicy(seed * 1009 + seat, favor_building=True) for seat in range(3)]
        while env.steps < 6:
            if obs["view"]["phase"] == "setup_settlement":
                matrix = [candidate_features(obs["view"], action["vertex"]) for action in obs["action_templates"]]
                contexts.append({"seed": seed, "seat": env.actor, "matrix": matrix})
                if example is None:
                    example = deepcopy(obs)
            obs = env.step(env.actor, bots[env.actor].choose_action(obs))["observation"]
    return contexts, example


def exact_proxy_evaluation(contexts, weights):
    rows = []
    for context in contexts:
        rewards = [production_reward(row) for row in context["matrix"]]
        probs = probabilities(context["matrix"], weights)
        rows.append({"seed": context["seed"], "seat": context["seat"],
                     "uniform_pips": 15 * statistics.fmean(rewards),
                     "policy_pips": 15 * sum(p * r for p, r in zip(probs, rewards)),
                     "oracle_pips": 15 * max(rewards),
                     "oracle_probability": sum(p for p, r in zip(probs, rewards)
                                               if math.isclose(r, max(rewards), abs_tol=1e-12)),
                     "entropy": -sum(p * math.log(p) for p in probs if p)})
    return {key: statistics.fmean(row[key] for row in rows)
            for key in ("uniform_pips", "policy_pips", "oracle_pips", "oracle_probability", "entropy")}


def synthetic_contexts(example, count):
    """Feature stress test only: shuffle resource terrain, keep desert/tokens."""
    contexts = []
    for seed in range(80001, 80001 + count):
        view = deepcopy(example["view"])
        tiles = [tile for tile in view["layout"]["hexes"].values() if tile["terrain"] not in ("desert", "sea")]
        terrain = [tile["terrain"] for tile in tiles]
        random.Random(seed).shuffle(terrain)
        for tile, kind in zip(tiles, terrain):
            tile["terrain"] = kind
        contexts.append({"seed": seed, "seat": 0,
                         "matrix": [candidate_features(view, a["vertex"]) for a in example["action_templates"]]})
    return contexts


def gradient_diagnostics(matrix, weights):
    probs = probabilities(matrix, weights)
    rewards = [production_reward(row) for row in matrix]
    exact = expected_gradient(matrix, probs, rewards)
    epsilon, numerical = 1e-5, []
    for j in range(len(weights)):
        plus, minus = list(weights), list(weights)
        plus[j] += epsilon
        minus[j] -= epsilon
        evaluate = lambda w: sum(p * r for p, r in zip(probabilities(matrix, w), rewards))
        numerical.append((evaluate(plus) - evaluate(minus)) / (2 * epsilon))
    rng, count = random.Random(999), 30000
    baseline = sum(p * r for p, r in zip(probs, rewards))
    totals, squares, raw_squares = [0.0] * len(weights), [0.0] * len(weights), [0.0] * len(weights)
    for _ in range(count):
        action = rng.choices(range(len(matrix)), weights=probs)[0]
        score = score_gradient(matrix, probs, action)
        for j, g in enumerate(score):
            estimate = (rewards[action] - baseline) * g
            totals[j] += estimate
            squares[j] += estimate * estimate
            raw_squares[j] += (rewards[action] * g) ** 2
    means = [total / count for total in totals]
    errors = [math.sqrt(max(0, sq / count - mean * mean) / count)
              for sq, mean in zip(squares, means)]
    return {"finite_difference_max_abs_error": max(abs(a - b) for a, b in zip(exact, numerical)),
            "samples": count, "exact_gradient": exact, "sampled_gradient": means,
            "sampled_standard_errors": errors,
            "max_standardized_error": max(abs(a - b) / se if se > 1e-12 else 0
                                           for a, b, se in zip(exact, means, errors)),
            "variance_trace_with_baseline": sum(sq / count - mean * mean for sq, mean in zip(squares, means)),
            "variance_trace_without_baseline": sum(sq / count - g * g for sq, g in zip(raw_squares, exact))}


def one_game(task):
    seed, seat, weights, mode, backend, max_steps, save_replay = task
    started = time.perf_counter()
    env = make_env(backend=backend, domestic_trade=False, max_steps=max_steps)
    obs = env.reset(seed=seed)
    learner = OpeningPolicy(seed * 1009 + seat, weights=weights, mode=mode)
    bots = [RandomPolicy(seed * 1009 + player, favor_building=True) for player in range(3)]
    try:
        while env.actor is not None:
            actor = env.actor
            action = learner.choose_action(obs) if actor == seat else bots[actor].choose_action(obs)
            obs = env.step(actor, action)["observation"]
    except Exception as exc:
        return {"seed": seed, "seat": seat, "outcome": "error", "error": f"{type(exc).__name__}: {exc}",
                "steps": env.steps, "decision": learner.decision}
    winner = env.game.winner
    row = {"seed": seed, "seat": seat, "outcome": "completed" if env.terminated else "truncated",
           "winner": winner, "win": winner == seat,
           "reward": (1.0 if winner == seat else -1.0) if env.terminated else None,
           "steps": env.steps, "turns": env.game.turn, "decision": learner.decision,
           "seconds": round(time.perf_counter() - started, 6)}
    if save_replay:
        row["replay"] = env.replay_record()
    return row


def train_outcomes(pool, output, initial_weights, *, training_seed, episodes, backend, max_steps,
                   batch_size=48, learning_rate=0.8):
    """One policy decision per trajectory, gamma=1, prior-batch mean baseline.

    A fresh batch is on-policy at frozen weights. Truncation aborts training;
    it must never masquerade as a terminal loss. The baseline uses only previous
    batches, so a sample's own return does not influence its baseline.
    """
    weights, curve = list(initial_weights), []
    baseline, rewards_seen, completed = 0.0, [], 0
    rng = random.Random(training_seed)
    seeds = list(range(10000 + training_seed * 100, 10000 + training_seed * 100 + episodes))
    rng.shuffle(seeds)
    with (output / "training-games.jsonl").open("w") as journal:
        for start in range(0, episodes, batch_size):
            batch_seeds = seeds[start:start + batch_size]
            tasks = [(seed, (start + i) % 3, weights, "learned", backend, max_steps, False)
                     for i, seed in enumerate(batch_seeds)]
            rows = list(pool.map(one_game, tasks, chunksize=1))
            gradient = [0.0] * len(weights)
            for row in rows:
                journal.write(json.dumps(row) + "\n")
                if row["outcome"] != "completed":
                    raise RuntimeError(f"training episode has no terminal return: {row}")
                if row["decision"] is None:
                    raise RuntimeError("learner did not make an opening decision")
                for j, score in enumerate(row["decision"]["gradient"]):
                    gradient[j] += (row["reward"] - baseline) * score
                rewards_seen.append(row["reward"])
            weights = [w + learning_rate * g / len(rows) for w, g in zip(weights, gradient)]
            completed += len(rows)
            record = {"episodes": completed, "batch_win_rate": statistics.fmean(row["win"] for row in rows),
                      "baseline_before_update": baseline, "weights": weights.copy()}
            curve.append(record)
            baseline = statistics.fmean(rewards_seen)
            dump(output / "curve.json", curve)
            write_model(output / "model.json", weights, objective="terminal_win_loss",
                        metadata={"training_seed": training_seed, "episodes": completed,
                                  "learning_rate": learning_rate, "batch_size": batch_size,
                                  "gamma": 1, "baseline": "mean_return_of_previous_batches"})
            print(f"outcomes {output.name}: {completed}/{episodes} cumulative win "
                  f"{(baseline + 1) / 2:.3f}", flush=True)
    return weights


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def cluster_interval(values, *, seed=909, samples=4000):
    rng = random.Random(seed)
    draws = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples)]
    return [percentile(draws, 0.025), percentile(draws, 0.975)]


def summarize_evaluation(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    by_seed, summary = {}, {}
    for arm, games in grouped.items():
        clusters = defaultdict(list)
        for row in games:
            if row["outcome"] == "error":
                raise RuntimeError(f"evaluation failure: {row}")
            clusters[row["seed"]].append(float(row["win"]))
        means = {seed: statistics.fmean(wins) for seed, wins in clusters.items()}
        by_seed[arm] = means
        summary[arm] = {
            "games": len(games), "seed_clusters": len(means), "wins": sum(row["win"] for row in games),
            "win_rate": statistics.fmean(row["win"] for row in games),
            "cluster_ci95": cluster_interval(list(means.values())),
            "truncated": sum(row["outcome"] == "truncated" for row in games),
            "errors": 0, "mean_steps": statistics.fmean(row["steps"] for row in games),
            "mean_opening_pips": statistics.fmean(row["decision"]["production_pips"] for row in games),
            "seat_win_rates": {str(seat): statistics.fmean(row["win"] for row in games if row["seat"] == seat)
                               for seat in range(3)},
            "replicate_win_rates": {str(rep): statistics.fmean(row["win"] for row in games
                                                              if row["replicate"] == rep)
                                    for rep in sorted({row["replicate"] for row in games})}}
    comparisons = {}
    for arm in grouped:
        if arm == "uniform":
            continue
        deltas = [by_seed[arm][seed] - by_seed["uniform"][seed] for seed in sorted(by_seed[arm])]
        comparisons[f"{arm}_minus_uniform"] = {"difference": statistics.fmean(deltas),
                                               "paired_cluster_ci95": cluster_interval(deltas)}
    for arm in ("terminal_warm", "terminal_scratch"):
        if arm in grouped:
            deltas = [by_seed[arm][seed] - by_seed["production"][seed] for seed in sorted(by_seed[arm])]
            comparisons[f"{arm}_minus_production"] = {"difference": statistics.fmean(deltas),
                                                      "paired_cluster_ci95": cluster_interval(deltas)}
    return {"arms": summary, "comparisons": comparisons,
            "interval_method": "4000 percentile bootstrap resamples of complete seed clusters, all three seats together",
            "notes": ["Truncations count as non-wins in evaluation and abort terminal training.",
                      "Training replicates are pooled equally by assigning one frozen replicate per test seed.",
                      "Intervals measure test-seed variation conditional on these trained models; they do not fully capture training variance.",
                      "Comparisons are exploratory and have no multiple-testing correction."]}


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    training_seeds = [13, 29, 47]
    configuration = vars(args).copy()
    configuration.update(training_replicates=training_seeds, scope="first_settlement_only", players=3,
                         scenario="base", target_vp=10, domestic_trade=False, continuation="weighted_random",
                         proxy_train_game_seeds=[1, args.context_seeds],
                         test_game_seeds=[50001, 50001 + args.test_seeds - 1])
    fingerprints = source_fingerprints(backend=args.backend)
    fingerprints["opening.py"] = hashlib.sha256(Path(sys.modules["catan_engine.opening"].__file__).read_bytes()).hexdigest()
    fingerprints["experiment_opening.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    native = list((Path(sys.modules["catan_engine.opening"].__file__).parent).glob("_catan_native*.so"))
    if native:
        fingerprints[native[0].name] = hashlib.sha256(native[0].read_bytes()).hexdigest()
    dump(output / "manifest.json", {"configuration": configuration, "source_fingerprints": fingerprints})
    contexts, example = contexts_for_seeds(range(1, args.context_seeds + 1), args.backend)
    heldout, _ = contexts_for_seeds(range(50001, 50001 + args.test_seeds), args.backend)
    synthetic = synthetic_contexts(example, args.test_seeds)
    dump(output / "example-observation.json", example)
    dump(output / "gradient-diagnostics.json", gradient_diagnostics(contexts[0]["matrix"], [0.2] * len(FEATURE_NAMES)))
    for name, data in (("train-contexts", contexts), ("test-contexts", heldout)):
        with (output / f"{name}.jsonl").open("w") as handle:
            for row in data:
                handle.write(json.dumps(row) + "\n")
    weights_by_arm = {"uniform": [[0.0] * len(FEATURE_NAMES)] * 3,
                      "pips": [[0.0] * len(FEATURE_NAMES)] * 3,
                      "balanced": [[0.0] * len(FEATURE_NAMES)] * 3, "production": []}
    proxy = {}
    for seed in training_seeds:
        trained = train_production([row["matrix"] for row in contexts], seed=seed,
                                   samples=args.proxy_samples, batch_size=64, learning_rate=1.0)
        directory = output / f"production-{seed}"
        directory.mkdir()
        dump(directory / "curve.json", trained["curve"])
        write_model(directory / "model.json", trained["weights"], objective="production_pips_div15",
                    metadata={"training_seed": seed, "samples": args.proxy_samples})
        weights_by_arm["production"].append(trained["weights"])
        proxy[str(seed)] = {"train": exact_proxy_evaluation(contexts, trained["weights"]),
                            "test": exact_proxy_evaluation(heldout, trained["weights"]),
                            "synthetic_resource_layouts": exact_proxy_evaluation(synthetic, trained["weights"])}
        print(f"production {seed}: held-out expected pips {proxy[str(seed)]['test']['policy_pips']:.3f}", flush=True)
    dump(output / "proxy-summary.json", proxy)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.outcome_episodes:
            for arm in ("terminal_warm", "terminal_scratch"):
                weights_by_arm[arm] = []
                for rep, seed in enumerate(training_seeds):
                    directory = output / f"{arm}-{seed}"
                    directory.mkdir()
                    initial = weights_by_arm["production"][rep] if arm == "terminal_warm" else [0.0] * len(FEATURE_NAMES)
                    weights_by_arm[arm].append(train_outcomes(
                        pool, directory, initial, training_seed=seed + (100 if arm == "terminal_scratch" else 0),
                        episodes=args.outcome_episodes, backend=args.backend, max_steps=args.max_steps))
        tasks, metadata = [], []
        for arm, models in weights_by_arm.items():
            mode = arm if arm in ("uniform", "pips", "balanced") else "learned"
            for index, seed in enumerate(range(50001, 50001 + args.test_seeds)):
                rep = index % 3
                for seat in range(3):
                    tasks.append((seed, seat, models[rep], mode, args.backend, args.max_steps,
                                  index < 2 and seat == 0))
                    metadata.append({"arm": arm, "replicate": rep})
        rows = []
        with (output / "evaluation-games.jsonl").open("w") as journal:
            for index, (row, meta) in enumerate(zip(pool.map(one_game, tasks, chunksize=1), metadata)):
                if "replay" in row:
                    directory = output / "replays"
                    directory.mkdir(exist_ok=True)
                    dump(directory / f"{meta['arm']}-seed-{row['seed']}-seat-{row['seat']}.json", row.pop("replay"))
                row.update(meta)
                rows.append(row)
                journal.write(json.dumps(row) + "\n")
                if (index + 1) % 120 == 0:
                    journal.flush()
                    print(f"evaluation: {index + 1}/{len(tasks)}", flush=True)
    summary = summarize_evaluation(rows)
    summary.update(wall_seconds=time.perf_counter() - started, configuration=configuration)
    dump(output / "summary.json", summary)
    for arm, metrics in summary["arms"].items():
        print(f"{arm}: {metrics['win_rate']:.3f}, CI {metrics['cluster_ci95']}, "
              f"truncations {metrics['truncated']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("python", "rust"), default="rust")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--context-seeds", type=int, default=180)
    parser.add_argument("--test-seeds", type=int, default=240)
    parser.add_argument("--proxy-samples", type=int, default=65536)
    parser.add_argument("--outcome-episodes", type=int, default=576)
    parser.add_argument("--max-steps", type=int, default=12000)
    args = parser.parse_args()
    if min(args.workers, args.context_seeds, args.proxy_samples, args.max_steps) < 1 or args.test_seeds < 3:
        parser.error("positive settings and at least three test seeds are required")
    if args.outcome_episodes < 0:
        parser.error("outcome episodes must be nonnegative")
    try:
        validate_seed_splits(args.context_seeds, args.outcome_episodes, args.test_seeds)
    except ValueError as error:
        parser.error(str(error))
    run(args)


if __name__ == "__main__":
    main()
