"""Study C2 of docs/benchmarks/bias-decoupling-and-player-physics-2026-12-04.md: the 3-6 player physics grid.

    PYTHONPATH=src python scripts/bias_decoupling_physics.py WORK_DIR --mode base|ck [--draws 2000]

Reads WORK_DIR/runs/bias-c2-<mode>-{homo,mixed}-{3p,4p,5pp,5pc,6pp,6pc}-2026-12-04, runs ``measure decouple`` on
the six homogeneous cells (seat inequality) and on the six mixed cells (algorithm gap) with the three physical
contrasts, and board-paired game-flow metrics (7-discards, 3:1/4:1 bank trades, length), writing
WORK_DIR/results/physics-<mode>/{PHYSICS.md, physics.json} (+ the two DECOUPLE reports).

Contrasts (A - B): roll window / off-turn bank trades ``5pc - 5pp``, ``6pc - 6pp`` (same boards, same n);
contest scaling ``5pp - 3p``, ``6pp - 4p`` (different boards: independent); fixed-board crowding ``4p - 3p``,
``6pp - 5pp`` (same boards).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

CELLS = ("3p", "4p", "5pp", "5pc", "6pp", "6pc")
PLAYERS = {"3p": 3, "4p": 4, "5pp": 5, "5pc": 5, "6pp": 6, "6pc": 6}
CONTRASTS = [("roll_window", "5pc", "5pp"), ("roll_window", "6pc", "6pp"), ("contest_scaling", "5pp", "3p"),
             ("contest_scaling", "6pp", "4p"), ("crowding", "4p", "3p"), ("crowding", "6pp", "5pp")]
DATE = "2026-12-04"


def run_dir(work: Path, mode: str, kind: str, cell: str) -> Path:
    return work / "runs" / f"bias-c2-{mode}-{kind}-{cell}-{DATE}"


def normal_rounds(turns: int, n: int, rule: str) -> float:
    """Rounds of normal (rolling) turns: the turn counter also counts special turns at 5-6 players."""
    if n >= 5 and rule == "classic":
        return turns / (n * n)
    if n >= 5:
        return turns / (2 * n)
    return turns / n


def flow_metrics(directory: Path) -> dict[str, object]:
    """Per game: mean per seat of 7-discards and 3:1/4:1 bank trades, rounds; keyed by board seed."""
    spec = json.loads((directory / "spec.json").read_text())
    n, rule = spec["rules"]["players"], spec["rules"].get("turn_rule", "paired")
    out = {"key": [], "discards": [], "bank34": [], "rounds": [], "discards_per_round": []}
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("outcome") != "completed" or row.get("winner") is None:
                continue
            seats = ((row.get("stats") or {}).get("seats")) or []
            if len(seats) != n:
                continue
            disc = np.mean([((s.get("flow") or {}).get("totals") or {}).get("discarded", 0) for s in seats])
            bank = np.mean([sum(int(((s.get("trading") or {}).get("bank_by_rate") or {}).get(r, {}).get("trades", 0))
                                for r in ("3:1", "4:1")) for s in seats])
            rounds = normal_rounds(int(row["turns"]), n, rule)
            out["key"].append(f"seed:{row.get('board_seed')}")
            out["discards"].append(float(disc))
            out["bank34"].append(float(bank))
            out["rounds"].append(rounds)
            out["discards_per_round"].append(float(disc) / max(rounds, 1e-9))
    return out


def board_means(m: dict[str, list], metric: str) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for k, v in zip(m["key"], m[metric]):
        acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def diff_ci(a: dict[str, float], b: dict[str, float], draws: int, seed: int) -> dict[str, object]:
    """A - B of board-mean metrics: paired over shared boards, else independent board resamples."""
    rng = np.random.default_rng(seed)
    shared = sorted(set(a) & set(b))
    if len(shared) >= 0.5 * min(len(a), len(b)):
        d = np.array([a[k] - b[k] for k in shared])
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
        point, paired = float(d.mean()), True
    else:
        va, vb = np.array(list(a.values())), np.array(list(b.values()))
        boots = [va[rng.integers(0, len(va), len(va))].mean() - vb[rng.integers(0, len(vb), len(vb))].mean()
                 for _ in range(draws)]
        point, paired = float(va.mean() - vb.mean()), False
    return {"point": point, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "paired": paired}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--mode", choices=("base", "ck"), required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--khb-draws", type=int, default=200)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from catan_engine.measure.decouple import decouple
    from catan_engine.measure.report import jsonable, write
    work, mode = args.work, args.mode
    out = work / "results" / f"physics-{mode}"
    idx = {c: i for i, c in enumerate(CELLS)}
    pairs = [(idx[a], idx[b]) for _, a, b in CONTRASTS]
    result: dict[str, object] = {"mode": mode, "cells": list(CELLS), "contrasts": CONTRASTS}

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    for kind in ("homo", "mixed"):
        dirs = [run_dir(work, mode, kind, c) for c in CELLS]
        present = [d for d in dirs if (d / "games.jsonl.gz").exists()]
        if len(present) != len(dirs):
            log(f"{kind}: missing {[d.name for d in dirs if d not in present]}")
            continue
        res = decouple(dirs, out=out / f"decouple-{kind}", draws=args.draws, khb_draws=args.khb_draws,
                       contrasts=pairs, log=log)
        cells = {}
        for c, run in zip(CELLS, res["runs"]):
            pos = run["positions"]
            cell = {"games": run["games"], "boards": run["boards"], "players": run["players"],
                    "beta_lin": pos["beta_lin"], "beta_quad": pos["beta_quad"],
                    "rms_debiased": pos["rms_debiased"], "rms_debiased_elo": pos["rms_debiased_elo"],
                    "rms_debiased_ci95": pos["rms_debiased_ci95"], "last_first": pos["last_first"],
                    "raw_rates": pos["raw_rates"]["rates"], "delta": [d["point"] for d in pos["delta"]]}
            if kind == "mixed":
                (con,) = run["policy_contrasts"]
                cell["algo_gap"] = {k: con[k] for k in ("logodds", "elo", "ame_sym", "rel_excess")}
                cell["algo_gap_pair"] = [con["a"], con["b"]]
            cells[c] = cell
        contrasts = []
        for (family, a, b), con in zip(CONTRASTS, res["contrasts"]):
            entry = {"family": family, "a": a, "b": b, "paired": con["paired"], "board_overlap": con["board_overlap"],
                     "d_beta_lin": con["beta_lin"], "d_beta_quad": con["beta_quad"],
                     "d_rms_elo": con["rms_debiased_elo"]}
            if "algo_gap_elo" in con:
                entry["d_algo_gap_elo"] = con["algo_gap_elo"]
                entry["d_algo_gap_logodds"] = con["algo_gap_logodds"]
                entry["d_algo_gap_ame_sym"] = con["algo_gap_ame_sym"]
            contrasts.append(entry)
        result[kind] = {"cells": cells, "contrasts": contrasts}
        # game flow
        flows = {c: flow_metrics(d) for c, d in zip(CELLS, dirs)}
        flow_cells = {c: {m: float(np.mean(f[m])) for m in ("discards", "bank34", "rounds", "discards_per_round")}
                      for c, f in flows.items()}
        flow_contrasts = []
        for k, (family, a, b) in enumerate(CONTRASTS):
            row = {"family": family, "a": a, "b": b}
            for m in ("discards", "bank34", "rounds", "discards_per_round"):
                row[m] = diff_ci(board_means(flows[a], m), board_means(flows[b], m), args.draws, 20261204 + k)
            flow_contrasts.append(row)
        result[kind]["flow_cells"] = flow_cells
        result[kind]["flow_contrasts"] = flow_contrasts
    write(out, "PHYSICS", result, physics_lines(result))
    log(f"wrote {out}/PHYSICS.md")
    return 0


def _ci(s, scale=1.0, d=3):
    if not s:
        return "n/a"
    c = s.get("ci95")
    return f"{scale * s['point']:+.{d}f}" + (f" [{scale * c[0]:+.{d}f}, {scale * c[1]:+.{d}f}]" if c else "")


def physics_lines(r: dict) -> list[str]:
    L = [f"# Player-count physics grid ({r['mode']})", ""]
    for kind in ("homo", "mixed"):
        if kind not in r:
            continue
        blk = r[kind]
        L += [f"## {'Homogeneous seat-order cells' if kind == 'homo' else 'Mixed algorithm-gap cells'}", "",
              "| cell | games | beta_lin | beta_quad | I_n Elo (debiased) | last-first AME pp | "
              + ("algo gap Elo | algo gap AME pp | " if kind == "mixed" else "")
              + "discards/seat | 3:1+4:1 trades/seat | rounds |",
              "|---" * (11 if kind == "mixed" else 9) + "|"]
        for c, cell in blk["cells"].items():
            f = blk["flow_cells"][c]
            row = [c, cell["games"], _ci(cell["beta_lin"]), _ci(cell["beta_quad"]) if cell["beta_quad"] else "n/a",
                   f"{cell['rms_debiased_elo']:.0f}", _ci(cell["last_first"]["ame_sym"], 100, 1)]
            if kind == "mixed":
                row += [_ci(cell["algo_gap"]["elo"], 1, 0), _ci(cell["algo_gap"]["ame_sym"], 100, 1)]
            row += [f"{f['discards']:.2f}", f"{f['bank34']:.2f}", f"{f['rounds']:.1f}"]
            L.append("| " + " | ".join(str(x) for x in row) + " |")
        L += ["", "| contrast | A - B | paired | d beta_lin | d beta_quad | d I_n Elo | "
              + ("d algo gap Elo | " if kind == "mixed" else "") + "d discards/seat | d bank 3:1/4:1 | d rounds |",
              "|---" * (10 if kind == "mixed" else 9) + "|"]
        for con, fl in zip(blk["contrasts"], blk["flow_contrasts"]):
            row = [con["family"], f"{con['a']} - {con['b']}", con["paired"], _ci(con["d_beta_lin"]),
                   _ci(con["d_beta_quad"]), _ci(con["d_rms_elo"], 1, 0)]
            if kind == "mixed":
                row.append(_ci(con.get("d_algo_gap_elo"), 1, 0))
            row += [_ci(fl["discards"], 1, 2), _ci(fl["bank34"], 1, 2), _ci(fl["rounds"], 1, 1)]
            L.append("| " + " | ".join(str(x) for x in row) + " |")
        L.append("")
    return L


if __name__ == "__main__":
    sys.exit(main())
