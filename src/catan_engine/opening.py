"""A small policy-gradient experiment: learn only the first setup settlement.

Features use the supplied public layout. Every later decision goes to the
unchanged weighted-random baseline, with a separate RNG for opening sampling.
The learning code and policy have no third-party dependencies.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
from typing import Sequence

from .rl import RandomPolicy

FEATURE_NAMES = (
    "brick_pips_div5", "lumber_pips_div5", "wool_pips_div5", "grain_pips_div5", "ore_pips_div5",
    "variety_div3", "brick_lumber_min", "wool_grain_min", "ore_grain_min",
    "generic_port", "matching_resource_port",
)
TERRAIN_INDEX = {"hills": 0, "forest": 1, "pasture": 2, "fields": 3, "mountains": 4}
RESOURCE_INDEX = {name: i for i, name in enumerate(("brick", "lumber", "wool", "grain", "ore"))}
MODEL_VERSION = 1


def candidate_features(view: dict, vertex: str) -> tuple[float, ...]:
    """Pips are dice outcomes out of 36; divide by 5 to keep scales readable.

    These are unblocked potential production rates, not realized income. A
    matching 2:1 port is scaled by the site's production of that resource.
    No card identities, history, game seed, or engine object are consulted.
    """
    rates = [0.0] * 5
    for tile in view["layout"]["hexes"].values():
        resource = TERRAIN_INDEX.get(tile["terrain"].lower())
        number = tile["number"]
        if vertex in tile["vertices"] and resource is not None and number is not None and number != 7:
            rates[resource] += (6 - abs(7 - number)) / 5
    generic, matching = 0.0, 0.0
    for port in view["layout"].get("ports", []):
        if vertex not in port["vertices"]:
            continue
        if port["ratio"] == 3:
            generic = 1.0
        elif port["ratio"] == 2:
            resource = RESOURCE_INDEX.get((port.get("resource") or "").lower())
            if resource is not None:
                matching = max(matching, rates[resource])
    return (*rates, sum(rate > 0 for rate in rates) / 3,
            min(rates[0], rates[1]), min(rates[2], rates[3]), min(rates[4], rates[3]),
            generic, matching)


def production_reward(features: Sequence[float]) -> float:
    """Total pips / 15, a bounded proxy whose optimum we can enumerate."""
    return sum(features[:5]) / 3


def probabilities(matrix: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
    if not matrix or not weights or not all(math.isfinite(w) for w in weights):
        raise ValueError("nonempty candidates and finite weights are required")
    if any(len(row) != len(weights) or not all(math.isfinite(x) for x in row) for row in matrix):
        raise ValueError("candidate features must match weights and be finite")
    logits = [sum(w * x for w, x in zip(weights, row)) for row in matrix]
    if not all(math.isfinite(logit) for logit in logits):
        raise ValueError("policy logits must be finite")
    peak = max(logits)
    values = [math.exp(logit - peak) for logit in logits]
    total = sum(values)
    return [value / total for value in values]


def score_gradient(matrix, probs, selected) -> tuple[float, ...]:
    """d log pi(a|o) / d theta = chosen features minus their policy mean."""
    return tuple(value - sum(p * row[j] for p, row in zip(probs, matrix))
                 for j, value in enumerate(matrix[selected]))


def expected_gradient(matrix, probs, rewards) -> tuple[float, ...]:
    baseline = sum(p * reward for p, reward in zip(probs, rewards))
    return tuple(sum(p * (reward - baseline) * row[j]
                     for p, reward, row in zip(probs, rewards, matrix))
                 for j in range(len(matrix[0])))


def train_production(contexts, *, seed: int, samples: int = 65536, batch_size: int = 64,
                     learning_rate: float = 1.0) -> dict:
    """Sampled REINFORCE with an exact, action-independent contextual baseline.

    Enumerating this known proxy lets us check the estimator against its exact
    gradient. Updates still use only sampled actions; the baseline is detached.
    """
    if not contexts or samples < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("positive training settings and contexts are required")
    rng, weights, curve = random.Random(seed), [0.0] * len(FEATURE_NAMES), []
    for start in range(0, samples, batch_size):
        gradient, rewards_seen = [0.0] * len(weights), []
        count = min(batch_size, samples - start)
        for _ in range(count):
            matrix = contexts[rng.randrange(len(contexts))]
            probs = probabilities(matrix, weights)
            rewards = [production_reward(row) for row in matrix]
            chosen = rng.choices(range(len(matrix)), weights=probs)[0]
            advantage = rewards[chosen] - sum(p * r for p, r in zip(probs, rewards))
            for j, score in enumerate(score_gradient(matrix, probs, chosen)):
                gradient[j] += advantage * score
            rewards_seen.append(rewards[chosen])
        weights = [w + learning_rate * g / count for w, g in zip(weights, gradient)]
        curve.append({"samples": start + count, "mean_sampled_reward": sum(rewards_seen) / count,
                      "weights": weights.copy()})
    return {"weights": weights, "curve": curve, "samples": samples, "seed": seed}


def write_model(path, weights, *, objective: str, metadata: dict | None = None):
    document = {"schema_version": MODEL_VERSION, "feature_names": list(FEATURE_NAMES),
                "weights": list(weights), "scope": "first_setup_settlement",
                "objective": objective, "metadata": metadata or {}}
    _validate_model(document)
    Path(path).write_text(json.dumps(document, indent=2) + "\n")


def _validate_model(document):
    if document.get("schema_version") != MODEL_VERSION or document.get("scope") != "first_setup_settlement":
        raise ValueError("unsupported opening model schema or scope")
    if document.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("opening model feature names do not match")
    weights = document.get("weights", [])
    if len(weights) != len(FEATURE_NAMES) or not all(type(w) in (int, float) and math.isfinite(w) for w in weights):
        raise ValueError("opening model requires finite weights for every feature")


def load_model(path):
    document = json.loads(Path(path).read_text())
    _validate_model(document)
    return document


class OpeningPolicy:
    def __init__(self, seed: int, *, weights=None, mode="learned"):
        if mode not in ("learned", "uniform", "pips", "balanced"):
            raise ValueError("unknown opening policy mode")
        self.weights = tuple([0.0] * len(FEATURE_NAMES) if weights is None else weights)
        if len(self.weights) != len(FEATURE_NAMES) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError("one finite weight per opening feature is required")
        self.mode, self.rng = mode, random.Random(seed ^ 0xCA7A)
        self.fallback = RandomPolicy(seed, favor_building=True)
        self.decision = None

    def choose_action(self, observation):
        view = observation["view"]
        own = view["you"]["id"]
        first = (view["phase"] == "setup_settlement" and self.decision is None and
                 not any(building["owner"] == own for building in view["buildings"].values()))
        if not first:
            return self.fallback.choose_action(observation)
        if view["scenario"]["id"] != "base" or view["expansions"] or len(view["players"]) != 3:
            raise NotImplementedError("opening experiment supports three-player base CATAN only")
        actions = observation["action_templates"]
        if not actions or any(a["type"] != "setup_settlement" for a in actions):
            raise ValueError("first-placement observation requires legal settlement candidates")
        matrix = [candidate_features(view, action["vertex"]) for action in actions]
        if self.mode in ("pips", "balanced"):
            scores = [15 * production_reward(row) + (6 * row[5] if self.mode == "balanced" else 0)
                      for row in matrix]
            best = max(scores)
            selected = self.rng.choice([i for i, value in enumerate(scores) if abs(value - best) < 1e-10])
            probs = None
        else:
            probs = probabilities(matrix, self.weights if self.mode == "learned" else [0.0] * len(self.weights))
            selected = self.rng.choices(range(len(actions)), weights=probs)[0]
        self.decision = {"action": deepcopy(actions[selected]), "features": matrix[selected],
                         "probability": probs[selected] if probs is not None else None,
                         "gradient": score_gradient(matrix, probs, selected) if probs is not None else None,
                         "production_pips": 15 * production_reward(matrix[selected]),
                         "oracle_pips": 15 * max(production_reward(row) for row in matrix),
                         "candidates": len(actions)}
        return deepcopy(actions[selected])


def uniform(seed):
    return OpeningPolicy(seed, mode="uniform")


def pips(seed):
    return OpeningPolicy(seed, mode="pips")


def balanced(seed):
    return OpeningPolicy(seed, mode="balanced")


def trained(seed):
    """Headless factory; point CATAN_OPENING_MODEL at an explicit checkpoint."""
    path = os.environ.get("CATAN_OPENING_MODEL")
    if not path:
        raise ValueError("set CATAN_OPENING_MODEL to an opening model JSON file")
    return OpeningPolicy(seed, weights=load_model(path)["weights"])
