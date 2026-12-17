#!/usr/bin/env python3
"""Control experiment: train only a coefficient on total production.

Reuse an opening run's saved contexts. Equal production must imply equal
probability, regardless of resource identities. This diagnoses map-specific
associations in the richer policy; it does not run additional Catan games.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from catan_engine.opening import FEATURE_NAMES, probabilities, production_reward, write_model
from experiment_opening import dump, exact_proxy_evaluation, synthetic_contexts


def train_scalar(contexts, *, seed, samples=65536, batch_size=64, learning_rate=10.0):
    rng, coefficient, curve = random.Random(seed), 0.0, []
    rewards_by_context = [[production_reward(row) for row in context["matrix"]] for context in contexts]
    for start in range(0, samples, batch_size):
        gradient = 0.0
        count = min(batch_size, samples - start)
        for _ in range(count):
            rewards = rng.choice(rewards_by_context)
            probs = probabilities([(reward,) for reward in rewards], [coefficient])
            mean = sum(p * r for p, r in zip(probs, rewards))
            selected = rng.choices(range(len(rewards)), weights=probs)[0]
            # Reward equals the only feature; detached baseline is its mean.
            gradient += (rewards[selected] - mean) ** 2
        coefficient += learning_rate * gradient / count
        curve.append({"samples": start + count, "coefficient": coefficient})
    weights = [coefficient / 3] * 5 + [0.0] * (len(FEATURE_NAMES) - 5)
    return {"weights": weights, "coefficient": coefficient, "curve": curve}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=65536)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    read_rows = lambda name: [json.loads(line) for line in (args.run / name).read_text().splitlines()]
    train = read_rows("train-contexts.jsonl")
    test = read_rows("test-contexts.jsonl")
    example = json.loads((args.run / "example-observation.json").read_text())
    synthetic = synthetic_contexts(example, len(test) // 3)
    summary = {}
    for seed in (13, 29, 47):
        result = train_scalar(train, seed=seed, samples=args.samples)
        directory = args.output / str(seed)
        directory.mkdir()
        write_model(directory / "model.json", result["weights"], objective="production_scalar_control",
                    metadata={"training_seed": seed, "samples": args.samples, "learning_rate": 10.0})
        dump(directory / "curve.json", result["curve"])
        summary[str(seed)] = {"coefficient": result["coefficient"],
                              "test": exact_proxy_evaluation(test, result["weights"]),
                              "synthetic_resource_layouts": exact_proxy_evaluation(synthetic, result["weights"])}
        print(f"scalar {seed}: test {summary[str(seed)]['test']['policy_pips']:.3f}, "
              f"rearranged {summary[str(seed)]['synthetic_resource_layouts']['policy_pips']:.3f}", flush=True)
    dump(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
