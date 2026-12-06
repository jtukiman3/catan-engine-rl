"""Compressed-state sample reduction study (docs/benchmarks/compressed-sample-reduction-2026-12-04.md).

    PYTHONPATH=src python scripts/compressed_sample_reduction_study.py --out OUT --cache CACHE \
        [--stage real aa mlmc live] [--only RUN ...] [--subsets 40] [--mlmc-reps 200] [--draws 1000]

Stages (results merged into ``OUT/study.json``; a finished (stage, run) is skipped on rerun):

- ``real``: the runs of ``scripts/measure_validation.py`` (``REAL_RUNS``) at their legal treatment points
  (``setup``; ``play`` too when legal): naive, the static legal covariates (``measure``), static + ``luck``,
  static + ``state_luck`` (PLS-d4) and static + ``state_luck:ridge``; and the forced static ``round:10``
  (post-treatment) for contrast. Variance-reduction factor = naive / adjusted board-clustered variance.
- ``aa``: the A/A control runs (``AA_RUNS``): ONE random rotation per board (the focal policy in a uniformly
  random seat; true excess exactly 0), random halves of the boards, every method at ``setup``: coverage of the
  95% CI, bias, spread. Plus the full-rotation check (rotations of a board are the same game: every method's
  estimate must be exactly 0).
- ``mlmc``: per real run, R in {10, 15}, alpha in {0.25, 0.5}: ``mlmc-reps`` random finished-board subsets, with
  and without the after-R luck correction: mean estimate vs the full-run naive (bias), spread across subsets,
  analytic SE, the decisions saved, compute-normalised efficiency, the surrogate-only bias, and Neyman alpha*.
- ``live``: the paired live runs under ``OUT/live`` (shared stream vs ``isolated_dice_rng``): naive and adjusted
  variance per run and the combined iteration-reduction multiplier ``Var_naive(shared) / Var_adj(isolated)``.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from catan_engine.compression.report import jsonable  # noqa: E402
from catan_engine.measure import adjust as E  # noqa: E402
from catan_engine.measure import mlmc as ML  # noqa: E402
from catan_engine.measure import points as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from measure_validation import AA_RUNS, REAL_RUNS  # noqa: E402

METHODS = {  # name: martingale family added to the static legal covariates (None: static only)
    "measure": None, "luck": "luck", "state_luck_pls": "state_luck:pls", "state_luck_ridge": "state_luck:ridge"}
LOAD = ["seat", "board", "luck"]   # loads every standard round, the board table and the luck replay


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def save(path: Path, stage: str, name: str, value) -> None:
    """Merge one (stage, run) result into the shared JSON under a file lock (stages run in parallel)."""
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        data.setdefault(stage, {})[name] = jsonable(value)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(path)


def done(path: Path, stage: str, name: str) -> bool:
    return path.exists() and name in json.loads(path.read_text()).get(stage, {})


def covariates(point: str, method: str) -> list[str]:
    static = P.legal(P.parse_point(point))
    fam = METHODS.get(method)
    return static + ([fam] if fam else []) if method != "naive" else []


def method_estimate(units, point: str, method: str, policy: str, *, draws: int, seed: int = E.SEED) -> dict:
    started = time.time()
    p = P.parse_point(point)
    cov = covariates(point, method)
    fitted = E.fit(units, p, cov, "win", seed=seed)
    e = E.policy_estimate(fitted, policy, draws=draws, seed=seed)
    keep = {k: e[k] for k in ("naive", "adjusted", "variance_reduction", "equivalent_games", "games", "boards",
                              "balance")}
    keep.update({"covariates": cov, "oos_r2": fitted.notes.get("oos_r2"),
                 "martingale": fitted.notes.get("martingale"), "seconds": round(time.time() - started, 1)})
    return keep


# ---------------------------------------------------------------------- stages

def stage_real(name, d, index, legal_point, args, out):
    units = E.load_units(d, LOAD, cache=args.cache, workers=args.workers, log=log)
    policy = units.spec["lineup"][index]
    points = ["setup"] + (["play"] if legal_point == "play" else [])
    res = {"policy": policy, "legal_point": legal_point, "games": len(units.games),
           "dropped": len(units.meta["dropped"]), "luck": units.meta.get("luck"),
           "state_features": units.meta.get("state_features"), "points": {}}
    for pt in points:
        res["points"][pt] = {m: method_estimate(units, pt, m, policy, draws=args.draws)
                             for m in ("naive", *METHODS)}
        log(f"{name} {pt}: " + ", ".join(f"{m} {v['variance_reduction']:.3f}x" for m, v in res["points"][pt].items()))
    # the forced static post-treatment state (what the refusal prevents)
    late = P.parse_point("turn:10")
    forced = E.policy_estimate(E.fit(units, late, ["seat", "board", "post_setup", "round:10"], "win"), policy,
                               draws=args.draws)
    res["forced_round10"] = {k: forced[k] for k in ("naive", "adjusted", "variance_reduction", "balance")}
    save(out, "real", name, res)


def stage_aa(name, d, args, out):
    units = E.load_units(d, LOAD, cache=args.cache, workers=args.workers, log=log)
    policy = units.spec["lineup"][0]
    games_of: dict[int, list[int]] = {}
    for g, b in enumerate(units.board_of_game):
        games_of.setdefault(int(b), []).append(g)
    boards = sorted(games_of)
    # full rotation: the rotations of a board are the same game, the excess is exactly 0 for every method
    full = {m: method_estimate(units, "setup", m, policy, draws=200) for m in ("naive", *METHODS)}
    full_check = {m: {"adjusted": v["adjusted"]["mean"], "se": v["adjusted"].get("se")} for m, v in full.items()}
    rng = np.random.default_rng(20261204)
    methods = ("naive", *METHODS)
    rows = {m: {"est": [], "covered": [], "se": [], "vr": []} for m in methods}
    for i in range(args.subsets):
        chosen = rng.choice(boards, size=len(boards) // 2, replace=False)
        games = [games_of[int(b)][rng.integers(len(games_of[int(b)]))] for b in chosen]
        sub = units.subset(games=games)
        for m in methods:
            e = method_estimate(sub, "setup", m, policy, draws=args.aa_draws, seed=E.SEED + i)
            a = e["adjusted"] if m != "naive" else e["naive"]
            r = rows[m]
            r["est"].append(a["mean"])
            r["covered"].append(bool(a["lo"] <= 0 <= a["hi"]))
            r["se"].append(a["se"])
            r["vr"].append(e["variance_reduction"] if m != "naive" else 1.0)
        if i % 10 == 9:
            log(f"A/A {name}: {i + 1}/{args.subsets}")
    summary = {}
    for m, r in rows.items():
        est = np.array(r["est"])
        summary[m] = {"coverage": float(np.mean(r["covered"])), "bias": float(est.mean()),
                      "bias_se": float(est.std(ddof=1) / np.sqrt(len(est))), "sd": float(est.std(ddof=1)),
                      "mean_se": float(np.mean(r["se"])), "mean_vr": float(np.mean(r["vr"])),
                      "empirical_vr": None}
    for m in methods:
        summary[m]["empirical_vr"] = float(summary["naive"]["sd"] ** 2 / summary[m]["sd"] ** 2)
    save(out, "aa", name, {"policy": policy, "boards": len(boards), "boards_per_subset": len(boards) // 2,
                           "subsets": args.subsets, "full_rotation": full_check, "methods": summary})


def stage_mlmc(name, d, index, args, out):
    units = E.load_units(d, LOAD, cache=args.cache, workers=args.workers, log=log)
    policy = units.spec["lineup"][index]
    B = len(np.unique(units.board_of_game))
    naive_fit = E.fit(units, P.parse_point("setup"), [], "win")
    naive = E.policy_estimate(naive_fit, policy, draws=200)["naive"]
    res = {"policy": policy, "boards": B, "games": len(units.games), "naive": naive, "settings": {}}
    for R in (10, 15):
        for luck in (False, True):
            ref = ML.mlmc_estimate(units, policy, R, 1.0, full=np.ones(B, bool), luck_after=luck)
            alpha_star = ML.neyman_alpha(ref["var_v"], ref["cov_vd"], ref["var_d"], ref["c_early"], ref["c_late"], B)
            for alpha in (0.25, 0.5):
                rng = np.random.default_rng(1000 * R + int(100 * alpha) + luck)
                th, se, cost, sur = [], [], [], []
                for _ in range(args.mlmc_reps):
                    o = ML.mlmc_estimate(units, policy, R, alpha, rng=rng, luck_after=luck)
                    th.append(o["theta"])
                    se.append(o["se"])
                    cost.append(o["cost_fraction"])
                    sur.append(o["surrogate_only"])
                th = np.array(th)
                var_s = float(th.var(ddof=1))
                total = naive["se"] ** 2 + var_s          # Var(E[theta|data]) + E[Var(theta|data)]
                c = float(np.mean(cost))
                key = f"R{R}-a{alpha}-{'luck' if luck else 'plain'}"
                res["settings"][key] = {
                    "R": R, "alpha": alpha, "luck_after": luck, "reps": args.mlmc_reps,
                    # conditional on this dataset E[theta | data] is the alpha = 1 estimate with the same
                    # correction (= the full naive without luck; with luck it also carries the realised,
                    # zero-mean, martingale average of this dataset)
                    "reference": ref["theta"], "mean_theta": float(th.mean()),
                    "bias_vs_reference": float(th.mean() - ref["theta"]),
                    "bias_vs_full_naive": float(th.mean() - naive["mean"]),
                    "bias_mc_se": float(th.std(ddof=1) / np.sqrt(len(th))),
                    "sd_over_subsets": float(np.sqrt(var_s)), "mean_analytic_se": float(np.mean(se)),
                    "total_se": float(np.sqrt(total)), "cost_fraction": c,
                    "decisions_saved": 1 - c,
                    "efficiency_vs_naive_same_compute": float((naive["se"] ** 2 / c) / total),
                    "surrogate_only_mean": float(np.mean(sur)),
                    "surrogate_only_bias": float(np.mean(sur) - naive["mean"]),
                    "alpha_star": alpha_star, "c_early": ref["c_early"], "c_late": ref["c_late"],
                    "var_v": ref["var_v"], "var_d": ref["var_d"], "cov_vd": ref["cov_vd"]}
                s = res["settings"][key]
                log(f"MLMC {name} {key}: bias {s['bias_vs_reference']:+.4f} (mc se {s['bias_mc_se']:.4f}), "
                    f"surrogate bias {s['surrogate_only_bias']:+.4f}, cost {c:.2f}, eff {s['efficiency_vs_naive_same_compute']:.2f}")
    save(out, "mlmc", name, res)


def stage_zero(name, d, index, args, out):
    """Empirical check of the martingale property: per window, the mean card / VP luck (and each state_luck
    column, with fold-0's state model) over the focal policy's seats and over the other seats, as z-scores
    (board-clustered SE). Every |z| should look like a draw from N(0, 1)."""
    from catan_engine.measure import martingale as MG
    units = E.load_units(d, LOAD, cache=args.cache, workers=args.workers, log=log)
    policy = units.spec["lineup"][index]
    cum = E.luck_cum(units)
    L, lnames = MG.luck_matrix(cum, units.game, units.players)
    fold, _ = MG.fold_of_rows(units.game, units.board_of_game, E.SEED)
    p = np.zeros((len(units.game), len(E.STANDARD_ROUNDS)))
    phi = np.zeros(p.shape + (2,))
    for j, r in enumerate(E.STANDARD_ROUNDS):
        S = units.covariates["post_setup" if r == 0 else f"round:{r}"][0]
        p[:, j], phi[:, j] = MG.value_model(S, units.won, fold != 0, "pls")
    Sm, snames = MG.state_matrix(cum, units.game, p, phi)
    test = fold == 0     # state columns: only rows the state model never saw are a fair check
    res = {"policy": policy, "groups": {}}
    for label, mask in (("focal", units.policy == policy), ("others", units.policy != policy)):
        zs = {}
        for M, names, rows in ((L, lnames, mask), (Sm, snames, mask & test)):
            board = units.board_of_game[units.game[rows]]
            for j, n in enumerate(names):
                v = M[rows, j]
                if not np.any(v):
                    continue
                var = E.cluster_var(v, board)
                zs[n] = float(v.mean() / np.sqrt(var)) if var > 0 else 0.0
        z = np.array(list(zs.values()))
        res["groups"][label] = {"columns": len(z), "max_abs_z": float(np.abs(z).max()),
                                "share_abs_z_gt_1.96": float(np.mean(np.abs(z) > 1.96)),
                                "mean_z2": float(np.mean(z ** 2)),
                                "window_z": {k: v for k, v in zs.items() if k.startswith(("luck.own.card", "luck.own.vp",
                                                                                         "state.w.card"))}}
    save(out, "zero", name, res)
    log(f"zero {name}: " + ", ".join(f"{g} max|z| {v['max_abs_z']:.2f} share>1.96 {v['share_abs_z_gt_1.96']:.2f}"
                                    for g, v in res["groups"].items()))


def stage_live(args, out):
    live = Path(args.out) / "live"
    pairs = {"base4p": ("crn-base4p-shared", "crn-base4p-iso"), "ck4p": ("crn-ck4p-shared", "crn-ck4p-iso")}
    for scen, (shared, iso) in pairs.items():
        if (args.only and scen not in args.only) or done(out, "live", scen):
            continue
        if not (live / shared / "games.jsonl.gz").exists() or not (live / iso / "games.jsonl.gz").exists():
            log(f"skip live {scen}: runs missing")
            continue
        res = {}
        board_values = {}   # (label, method) -> {board: mean per-game value}
        for label, run in (("shared", shared), ("isolated", iso)):
            units = E.load_units(live / run, LOAD, cache=args.cache, workers=args.workers, log=log)
            policy = units.spec["lineup"][0]
            res[label] = {"run": run, "games": len(units.games), "policy": policy,
                          "methods": {m: method_estimate(units, "setup", m, policy, draws=args.draws)
                                      for m in ("naive", *METHODS)}}
            for m in ("naive", *METHODS):
                fitted = E.fit(units, P.parse_point("setup"), covariates("setup", m), "win")
                n_, a_, _ = E.per_game(units.won, fitted.m, units.policy == policy, units.game, len(units.games))
                board_values[(label, m)] = E._board_means(a_, units.board_of_game)
        # joint board bootstrap (the two runs share their boards) of Var(shared naive) / Var(label + method)
        common = sorted(set(board_values[("shared", "naive")]) & set(board_values[("isolated", "naive")]))
        rng = np.random.default_rng(20261204)
        picks = rng.integers(0, len(common), size=(2000, len(common)))
        base_b = np.array([board_values[("shared", "naive")][b] for b in common])
        res["multiplier_ci"] = {}
        for (label, m), vals in board_values.items():
            v = np.array([vals[b] for b in common])
            ratio = [np.var(base_b[pk], ddof=1) / np.var(v[pk], ddof=1) for pk in picks]
            res["multiplier_ci"][f"{label}+{m}"] = {
                "point": float(np.var(base_b, ddof=1) / np.var(v, ddof=1)),
                "lo": float(np.percentile(ratio, 2.5)), "hi": float(np.percentile(ratio, 97.5))}
        base = res["shared"]["methods"]["naive"]["naive"]["var"]
        res["multipliers"] = {
            f"{label}+{m}": base / res[label]["methods"][m]["adjusted"]["var"]
            for label in ("shared", "isolated") for m in ("naive", *METHODS)
            if res[label]["methods"][m]["adjusted"]["var"]}
        res["multipliers"]["isolated+naive"] = base / res["isolated"]["methods"]["naive"]["naive"]["var"]
        res["multipliers"]["shared+naive"] = 1.0
        save(out, "live", scen, res)
        log(f"live {scen}: " + ", ".join(f"{k} {v:.2f}x" for k, v in res["multipliers"].items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--aa-draws", type=int, default=400)
    parser.add_argument("--subsets", type=int, default=40)
    parser.add_argument("--mlmc-reps", type=int, default=200)
    parser.add_argument("--stage", nargs="+", default=["real", "zero", "aa", "mlmc", "live"])
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "study.json"
    for stage in args.stage:
        if stage == "live":
            stage_live(args, out)
            continue
        runs = AA_RUNS if stage == "aa" else REAL_RUNS
        if stage == "zero":   # every run: A/A controls (focal = first lineup entry) and the real runs
            runs = {**{k: (v, 0, "setup") for k, v in AA_RUNS.items()}, **REAL_RUNS}
        for name, value in runs.items():
            d = value if stage == "aa" else value[0]
            if (args.only and name not in args.only) or done(out, stage, name):
                continue
            if not Path(d).exists():
                log(f"skip {stage} {name}: {d} missing")
                continue
            log(f"{stage} {name}")
            started = time.time()
            if stage == "real":
                stage_real(name, d, value[1], value[2], args, out)
            elif stage == "aa":
                stage_aa(name, d, args, out)
            elif stage == "mlmc":
                stage_mlmc(name, d, value[1], args, out)
            elif stage == "zero":
                stage_zero(name, d, value[1], args, out)
            log(f"{stage} {name} done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
