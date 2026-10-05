#!/usr/bin/env python3
"""Optional figure: final-VP distribution of non-winning seats per configuration.

Reads the summary JSON written by scripts/experiment_trader.py. Requires
matplotlib; exits quietly without it (the project itself is stdlib-only).

  python scripts/plot_trader_experiment.py docs/benchmarks/trader-experiment-2026-10-05.json \
      docs/benchmarks/trader-experiment-2026-10-05-loser-vp.png
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ROLE_COLOR = {"nontrader": "#2a78d6", "trader": "#eb6834"}   # validated pair (light surface)
ROLE_LABEL = {"nontrader": "Non-trader seats", "trader": "Trader seats"}
TITLES = {"control": "(a) 0 traders", "1T": "(b) 1 trader", "2T": "(c) 2 traders",
          "3T": "(d) 3 traders", "4T": "(e) 4 traders"}


def main(summary_path: str, output: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; figure skipped")
        return
    summary = json.loads(Path(summary_path).read_text())["summary"]
    configs = [c for c in TITLES if c in summary]
    values = range(2, 10)
    fig, axes = plt.subplots(1, len(configs), figsize=(2.6 * len(configs), 2.9), sharey=True,
                             facecolor=SURFACE)
    for ax, config in zip(axes, configs):
        histograms = summary[config]["final_vp"]["loser_vp_histogram"]
        roles = [r for r in ("nontrader", "trader") if r in histograms]
        width = 0.8 / len(roles)
        for i, role in enumerate(roles):
            counts = {int(k): v for k, v in histograms[role].items()}
            total = sum(counts.values())
            shares = [counts.get(v, 0) / total for v in values]
            offset = (i - (len(roles) - 1) / 2) * width
            ax.bar([v + offset for v in values], shares, width=width - 0.04, color=ROLE_COLOR[role],
                   edgecolor=SURFACE, linewidth=1, label=ROLE_LABEL[role], zorder=2)
        ax.set_facecolor(SURFACE)
        ax.set_title(TITLES[config], color=INK, fontsize=10, loc="left")
        ax.set_xticks(list(values))
        ax.tick_params(colors=INK_2, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlabel("Final VP (losing seats)", color=INK_2, fontsize=8)
    axes[0].set_ylabel("Share of losing seat-games", color=INK_2, fontsize=8)
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, labelcolor=INK, ncols=2)
    fig.suptitle("Final VP of non-winning seats, 4-player base CATAN, Builder base policy",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    print(output)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
