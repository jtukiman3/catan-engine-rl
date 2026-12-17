#!/usr/bin/env python3
"""Plot a completed opening experiment; requires the existing matplotlib."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/catan-opening-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from catan_engine.opening import candidate_features, probabilities

LABELS = {"uniform": "Uniform opening", "pips": "Greedy production", "balanced": "Production + variety",
          "production": "Production REINFORCE", "terminal_warm": "Win/loss, production start",
          "terminal_scratch": "Win/loss, zero start"}


def read(path):
    return json.loads(path.read_text())


def figures(run):
    summary = read(run / "summary.json")
    proxy = read(run / "proxy-summary.json")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for seed in (13, 29, 47):
        curve = read(run / f"production-{seed}" / "curve.json")
        block = 32
        xs = [curve[min(i + block, len(curve)) - 1]["samples"] for i in range(0, len(curve), block)]
        ys = [15 * statistics.fmean(row["mean_sampled_reward"] for row in curve[i:i + block])
              for i in range(0, len(curve), block)]
        axes[0].plot(xs, ys, label=f"Training seed {seed}", linewidth=1.5)
    axes[0].axhline(proxy["13"]["test"]["uniform_pips"], color="#888888", linestyle="--", label="Uniform")
    axes[0].axhline(proxy["13"]["test"]["oracle_pips"], color="#222222", linestyle=":", label="Exact maximum")
    axes[0].set(xlabel="Sampled opening decisions", ylabel="Production pips (moving mean)",
                title="The sampled gradient learns the known objective")
    axes[0].legend(fontsize=8, loc="lower right")
    arms = list(LABELS)
    for index, arm in enumerate(arms):
        metrics = summary["arms"][arm]
        rate, ci = metrics["win_rate"], metrics["cluster_ci95"]
        axes[1].errorbar(100 * rate, index,
                         xerr=[[100 * (rate - ci[0])], [100 * (ci[1] - rate)]],
                         fmt="o", color="#287c8e", capsize=4)
        axes[1].text(100 * ci[1] + 1, index, f"{rate:.1%}", va="center", fontsize=9)
    axes[1].set_yticks(range(len(arms)), [LABELS[arm] for arm in arms])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Game win rate (%)", title="Only the first settlement changes")
    axes[1].axvline(100 / 3, color="#bbbbbb", linestyle="--")
    axes[1].set_xlim(0, max(75, max(summary["arms"][arm]["cluster_ci95"][1] for arm in arms) * 100 + 8))
    figure.suptitle("Opening placement against two frozen weighted-random bots\n"
                    "10 VP · no player trades · 720 test games per policy · intervals cluster all three seats by seed",
                    fontsize=12)
    figure.savefig(run / "learning-and-results.png", dpi=180)
    figure.savefig(run / "learning-and-results.svg")
    plt.close(figure)

    example = read(run / "example-observation.json")
    view, layout = example["view"], example["view"]["layout"]
    actions = example["action_templates"]
    matrix = [candidate_features(view, action["vertex"]) for action in actions]
    weights = read(run / "production-13" / "model.json")["weights"]
    probs = probabilities(matrix, weights)
    colors = {"forest": "#b7d5b0", "hills": "#dcae94", "fields": "#eddb93",
              "pasture": "#c8dfa1", "mountains": "#bdc5ce", "desert": "#e9d5af"}
    figure, axis = plt.subplots(figsize=(7, 7), layout="constrained")
    for tile in layout["hexes"].values():
        points = [(layout["vertices"][v]["x"], layout["vertices"][v]["y"]) for v in tile["vertices"]]
        axis.add_patch(Polygon(points, facecolor=colors[tile["terrain"]], edgecolor="white", linewidth=2))
        axis.text(tile["x"], tile["y"], str(tile["number"] or "—"), ha="center", va="center", color="#444444")
    coords = [(layout["vertices"][a["vertex"]]["x"], layout["vertices"][a["vertex"]]["y"]) for a in actions]
    axis.scatter([c[0] for c in coords], [c[1] for c in coords],
                 s=[20 + 900 * p for p in probs], c=probs, cmap="viridis", edgecolors="#333333", linewidths=0.6)
    for index in sorted(range(len(actions)), key=lambda i: probs[i], reverse=True)[:3]:
        x, y = coords[index]
        axis.annotate(f"{actions[index]['vertex']}\n{probs[index]:.1%}", (x, y), xytext=(8, 10),
                      textcoords="offset points", fontsize=9,
                      bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.axis("off")
    axis.set_title("A learned distribution over legal first settlements\n"
                   "Circle size shows probability; one frozen production model", pad=16)
    figure.savefig(run / "opening-probabilities.png", dpi=180)
    figure.savefig(run / "opening-probabilities.svg")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    figures(parser.parse_args().run)
