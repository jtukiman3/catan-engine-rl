"""Markdown tables from ``study.json`` (scripts/compressed_sample_reduction_study.py) for the benchmark note.

    python scripts/compressed_sample_reduction_tables.py OUT/study.json > tables.md
"""
from __future__ import annotations

import json
import sys

METHODS = ("naive", "measure", "luck", "state_luck_pls", "state_luck_ridge")


def pp(x, d=1):
    return "n/a" if x is None else f"{100 * x:+.{d}f}"


def ci(e):
    return f"{pp(e['mean'])} [{pp(e['lo'])}, {pp(e['hi'])}]"


def fx(x):
    return "n/a" if x is None else f"{x:.2f}x"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def real(data):
    lines = ["### Real A/B runs: variance reduction at legal treatment points", ""]
    rows = []
    for name, r in data.get("real", {}).items():
        for pt, block in r["points"].items():
            row = [name, pt, r["games"]]
            for m in METHODS:
                e = block[m]
                a = e["naive"] if m == "naive" else e["adjusted"]
                cell = ci(a) if m in ("naive", "state_luck_pls") else ""
                row.append((cell + " " if cell else "") + fx(e["variance_reduction"] if m != "naive" else 1.0)
                           + ("" if e["balance"]["ok"] or m == "naive" else " BAL!"))
            rows.append(row)
    lines += table(["run", "point", "games", "naive (pp)", "measure", "luck", "state_luck PLS-d4", "state_luck ridge"],
                   rows)
    rows = []
    for name, r in data.get("real", {}).items():
        pt = r["legal_point"]
        b = r["points"][pt]
        sl = b["state_luck_pls"]
        f = r["forced_round10"]
        rows.append([name, pt, ci(b["naive"]["naive"]), ci(sl["adjusted"]), sl["equivalent_games"],
                     ci(f["adjusted"]), ci(f["balance"]) + ("" if f["balance"]["ok"] else " FAIL")])
    lines += ["### Leakage contrast: static round:10 (refused) vs state_luck at the legal point", ""]
    lines += table(["run", "legal point", "naive", "state_luck (PLS)", "equiv. games", "forced static round:10",
                    "round:10 balance"], rows)
    return lines


def zero(data):
    rows = []
    for name, r in data.get("zero", {}).items():
        for g, v in r["groups"].items():
            rows.append([name, g, v["columns"], f"{v['max_abs_z']:.2f}", f"{v['share_abs_z_gt_1.96']:.3f}",
                         f"{v['mean_z2']:.2f}"])
    return (["### Martingale columns have mean 0 (z-scores by seat group)", ""]
            + table(["run", "seats", "columns", "max |z|", "share |z| > 1.96", "mean z^2"], rows))


def aa(data):
    rows = []
    for name, r in data.get("aa", {}).items():
        for m in METHODS:
            v = r["methods"][m]
            rows.append([name, m, f"{v['coverage']:.2f}", f"{pp(v['bias'], 2)} +- {100 * v['bias_se']:.2f}",
                         f"{100 * v['sd']:.2f}", f"{100 * v['mean_se']:.2f}", fx(v["mean_vr"]), fx(v["empirical_vr"])])
    full = []
    for name, r in data.get("aa", {}).items():
        worst = max(abs(v["adjusted"]) for v in r["full_rotation"].values())
        full.append([name, f"{worst:.2e}"])
    return (["### A/A (one random rotation per board, half the boards, setup point)", ""]
            + table(["run", "method", "coverage", "bias (pp)", "sd (pp)", "mean SE (pp)", "VR (reported)",
                     "VR (empirical sd^2)"], rows)
            + ["Full-rotation A/A (identical games): largest |estimate| over the methods", ""]
            + table(["run", "max |estimate|"], full))


def mlmc(data):
    rows = []
    for name, r in data.get("mlmc", {}).items():
        for key, s in r["settings"].items():
            rows.append([name, s["R"], s["alpha"], "yes" if s["luck_after"] else "no",
                         f"{pp(s['bias_vs_reference'], 2)} +- {100 * s['bias_mc_se']:.2f}",
                         pp(s["surrogate_only_bias"], 2), f"{s['decisions_saved']:.2f}",
                         f"{100 * s['total_se']:.2f}", f"{100 * r['naive']['se']:.2f}",
                         fx(s["efficiency_vs_naive_same_compute"]), f"{s['alpha_star']:.2f}"])
    return (["### MLMC (finish a random alpha of the boards; surrogate = cross-fitted PLS-d4 win model at round R)", ""]
            + table(["run", "R", "alpha", "luck after R", "bias vs alpha=1 (pp)", "surrogate-only bias (pp)",
                     "decisions saved", "SE (pp)", "full naive SE (pp)", "efficiency at equal compute", "alpha*"],
                    rows))


def live(data):
    rows = []
    for scen, r in data.get("live", {}).items():
        for label in ("shared", "isolated"):
            for m in METHODS:
                e = r[label]["methods"][m]
                a = e["naive"] if m == "naive" else e["adjusted"]
                c = r.get("multiplier_ci", {}).get(f"{label}+{m}")
                rows.append([scen, label, m, ci(a), f"{100 * a['se']:.2f}",
                             fx(r["multipliers"].get(f"{label}+{m}")),
                             f"{c['point']:.2f}x [{c['lo']:.2f}, {c['hi']:.2f}]" if c else "n/a"])
    return (["### Live CRN runs (150 boards x 4 rotations each)", ""]
            + table(["scenario", "dice stream", "method", "estimate (pp)", "SE (pp)",
                     "multiplier vs shared naive", "board-variance ratio [95% joint bootstrap]"], rows))


def main() -> int:
    data = json.load(open(sys.argv[1]))
    lines = real(data) + zero(data) + aa(data) + mlmc(data) + live(data)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
