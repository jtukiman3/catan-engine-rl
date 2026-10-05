"""A tiny policy-gradient lesson, independent of the Catan engine.

Run: python examples/reinforce_opening.py

Two toy settlement sites, one shared weight, no dependencies.
Production is a teaching reward here; this does not simulate Catan wins.
"""

import math
import random


SITES = ("A", "B")
FEATURES = (10 / 15, 3 / 15)  # Each site's production pips, scaled.
PRODUCTION_REWARDS = (10 / 15, 3 / 15)


def probabilities(weight):
    scores = [weight * feature for feature in FEATURES]
    # Softmax: turn scores into probabilities; subtract max for stability.
    exp_scores = [math.exp(score - max(scores)) for score in scores]
    return [value / sum(exp_scores) for value in exp_scores]


def update(weight, chosen, reward, baseline, learning_rate=1.0):
    probs = probabilities(weight)
    expected_feature = sum(p * x for p, x in zip(probs, FEATURES))

    advantage = reward - baseline
    # Derivative of log(probability of the chosen site) wrt shared weight.
    gradient = FEATURES[chosen] - expected_feature
    new_weight = weight + learning_rate * advantage * gradient
    return new_weight, advantage, gradient


def show_update(title, chosen, reward, baseline):
    weight = 0.0  # Reset each example: both sites initially have 50% chance.
    before = probabilities(weight)
    after_weight, advantage, gradient = update(weight, chosen, reward, baseline)
    after = probabilities(after_weight)
    print(f"\n{title}")
    print(f"  Chose {SITES[chosen]}: reward={reward:.4f}, baseline={baseline:.4f}")
    print(f"  advantage={advantage:+.4f}, gradient={gradient:+.4f}")
    print(f"  weight: {weight:+.4f} -> {after_weight:+.4f}")
    print(f"  P(A): {before[0]:.2%} -> {after[0]:.2%}")
    print(f"  P(B): {before[1]:.2%} -> {after[1]:.2%}")


def train(steps=2000):
    rng = random.Random(7)
    weight = 0.0
    print("\nLearning from sampled choices (production reward):")
    print(f"  step=   0  weight={weight:+.4f}  P(A)={probabilities(weight)[0]:.2%}")
    for step in range(1, steps + 1):
        probs = probabilities(weight)
        # Exact expected reward is available in this tiny teaching problem.
        # Compute it BEFORE sampling: baseline does not depend on the choice.
        baseline = sum(p * r for p, r in zip(probs, PRODUCTION_REWARDS))
        chosen = 0 if rng.random() < probs[0] else 1
        reward = PRODUCTION_REWARDS[chosen]
        weight, _, _ = update(weight, chosen, reward, baseline)
        if step in (10, 100, 1000, steps):
            print(f"  step={step:4d}  weight={weight:+.4f}  P(A)={probabilities(weight)[0]:.2%}")


def main():
    baseline = sum(PRODUCTION_REWARDS) / 2  # Expected reward at weight=0.
    show_update("1. A gives above-baseline production", 0, PRODUCTION_REWARDS[0], baseline)
    show_update("2. B gives below-baseline production", 1, PRODUCTION_REWARDS[1], baseline)
    # A separate hypothetical objective: reward B for a successful outcome.
    show_update("3. B instead gets a positive win reward (baseline=0)", 1, 1.0, 0.0)
    train()


if __name__ == "__main__":
    main()
