#!/usr/bin/env python3
"""Empirical check of Propositions 1 and 2 of docs/benchmarks/state-compression-theory-2026-12-01.md (flat models).

Refits part 1's R3 board-bootstrap retrains (turn-start regime) with part 1's fitters
(``compression_robustness``) and keeps every eval-bank candidate's SCORE, not only the pick:

- ``boot``: 50 board bootstraps of all bbb train games (part 1's R3 seeds ``[SEED, 3, r]``),
- ``boot800``: 50 board bootstraps of part 2's fixed 800-game subset (``[SEED, 6]`` subset,
  ``[SEED, 7, r]`` multiplicities; part 2 / converged R3 used units 0..5 of these).

Arms: pls_d2, pls_d8, logit_56, raw_flat (part 1's), plus ``pls_d2_fixP`` (diagnostic): PLS-d2 with the
rotation P fitted ONCE on the regime's unweighted training data and held fixed across retrains, which is
Proposition 1's setting (P fixed); part 1's pls_d2 refits P inside every bootstrap.

Scores per candidate (both bank arms, as_is / projected):
- ``decision``: logit of the weighted mean afterstate win probability (part 1's turn-start scorer, a
  monotone map of what is argmaxed, so the first-argmax pick is identical);
- ``linear``: weighted mean afterstate logit (exactly linear in w, Proposition 1's object).

Prop 1: per within-position option pair, Var over retrains of the score difference, compared across arms.
Prop 2: per position, top-2 options by mean score; gap mean mu / sd sigma over retrains; predicted
agreement 1 - 2 Phi(|mu|/sigma) Phi(-|mu|/sigma) vs observed pairwise pick agreement across retrains.

    python scripts/compression_theory_check.py run --r ../r --out ../theory-check --workers 4
    python scripts/compression_theory_check.py report --r ../r --out ../theory-check
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_robustness as rb  # noqa: E402

SEED = rb.SEED
ARMS = ("pls_d2", "pls_d8", "logit_56", "raw_flat", "pls_d2_fixP")
REGIMES = ("boot", "boot800")
KINDS = ("decision", "linear")
PAIRS = (("pls_d2", "logit_56"), ("pls_d2_fixP", "logit_56"), ("pls_d8", "logit_56"),
         ("pls_d2", "pls_d2_fixP"), ("logit_56", "raw_flat"))
BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9)
DEGENERATE = 1e-12   # variance / sd below this = no variation (identical options or identical fits)


# ====================================================================== math (tested)

def norm_cdf(x):
    x = np.asarray(x, np.float64)
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[np.float64])(x / math.sqrt(2.0)))


def predicted_agreement(mu, sigma) -> np.ndarray:
    """Probability two independent N(mu, sigma^2) gap draws have the same sign: 1 - 2 Phi(r) Phi(-r), r=|mu|/sigma.
    sigma == 0: 1 (deterministic); mu == sigma == 0 also 1 (an exact tie is always broken the same way)."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, np.float64), np.asarray(sigma, np.float64))
    out = np.ones(mu.shape)
    ok = sigma > DEGENERATE
    r = np.abs(mu[ok]) / sigma[ok]
    out[ok] = 1.0 - 2.0 * norm_cdf(r) * norm_cdf(-r)
    return out


def binary_agreement(wins: np.ndarray) -> float:
    """[R] booleans (option i beat j in retrain r) -> fraction of retrain pairs (r < s) with the same winner."""
    R, k = len(wins), int(np.sum(wins))
    if R < 2:
        return 1.0
    return float((k * (k - 1) + (R - k) * (R - k - 1)) / (R * (R - 1)))


def pair_diff_variances(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[R, m] scores of one position's options -> (i, j, Var_r(S[:, i] - S[:, j])) for all i < j (ddof 1)."""
    i, j = np.triu_indices(S.shape[1], 1)
    D = S[:, i] - S[:, j]
    return i, j, D.var(axis=0, ddof=1)


def top2_gap(S: np.ndarray) -> dict:
    """[R, m] scores -> top-2 options by mean score (first index on ties), gap stats and the
    observed agreement of the restricted (top-2 only) choice; the tie rule is first index wins."""
    mean = S.mean(0)
    order = np.argsort(-mean, kind="stable")
    a = int(order[0])
    # runner-up = best option whose score is not identical to a's in every retrain (identical options = an
    # exact tie the first-index rule always breaks the same way; raw_flat cannot tell many roads apart)
    distinct = [int(o) for o in order[1:] if np.max(np.abs(S[:, a] - S[:, o])) > DEGENERATE]
    b = distinct[0] if distinct else int(order[1])
    lo, hi = min(a, b), max(a, b)
    gap = S[:, a] - S[:, b]
    lo_wins = S[:, lo] >= S[:, hi]          # first argmax among the two
    mu, sigma = float(gap.mean()), float(gap.std(ddof=1)) if len(gap) > 1 else 0.0
    return {"a": a, "b": b, "skipped_identical": int(list(order).index(b) - 1), "mu": mu, "sigma": sigma, "abs_z": abs(mu) / sigma if sigma > DEGENERATE else math.inf,
            "pred": float(predicted_agreement(mu, sigma)), "obs_top2": binary_agreement(lo_wins),
            "p_a": float(np.mean(gap > 0) + 0.5 * np.mean(gap == 0))}


# ====================================================================== fitting (part 1's fitters)

class G:
    base800: np.ndarray | None = None
    fixedP: dict = {}


def regime_mult(regime: str, r: int) -> np.ndarray:
    board_of_game = rb.State.bbb["board_train"]
    if regime == "boot":
        return rb.board_multiplicity(board_of_game, np.random.default_rng([SEED, 3, r]))
    mult = np.zeros(len(board_of_game))
    mult[G.base800] = rb.board_multiplicity(board_of_game[G.base800], np.random.default_rng([SEED, 7, r]))
    return mult


def setup() -> None:
    board_of_game = rb.State.bbb["board_train"]
    G.base800 = rb.sample_games_by_board(board_of_game, 800, np.random.default_rng([SEED, 6]))
    for regime in REGIMES:
        if regime == "boot":
            mult = None
        else:
            mult = np.zeros(len(board_of_game))
            mult[G.base800] = 1.0
        cache: dict = {}
        rb._pls_rotations(rb.bbb_fitdata("train", mult).compact(), cache)   # P on the unweighted regime data
        G.fixedP[regime] = cache["pls"]


def run_task(task: dict) -> dict:
    t0 = time.time()
    regime, r = task["regime"], task["boot"]
    train = rb.bbb_fitdata("train", regime_mult(regime, r)).compact()
    val = rb.bbb_fitdata("val")
    evalb = rb.State.banks["eval"]
    cache: dict = {}
    out = {"regime": regime, "boot": r, "arms": {}}
    for name in task["arms"]:
        if name == "pls_d2_fixP":
            fitted, _ = rb.ARMS["pls_d2"].fit(train, val, {"pls": G.fixedP[regime]})
        else:
            fitted, _ = rb.ARMS[name].fit(train, val, cache)
        res = {"val_loss": rb.weighted_log_loss(fitted.logits(val.X), val.y, val.w)}
        for ba in rb.BANK_ARMS:
            p = rb.score_bank(fitted, evalb, ba, "prob")
            res[f"picks|{ba}"] = rb.picks_from_scores(evalb, p)
            pc = np.clip(p, 1e-15, 1 - 1e-15)
            res[f"decision|{ba}"] = np.log(pc) - np.log1p(-pc)
            res[f"linear|{ba}"] = rb.score_bank(fitted, evalb, ba, "linear")
        out["arms"][name] = res
    out["seconds"] = round(time.time() - t0, 1)
    out["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def run(args, log) -> None:
    rb.load_state(args.r, need_flat="raw_flat" in args.arms)
    if args.max_eval_positions:
        b = rb.State.banks["eval"]
        b["positions"] = b["positions"][: args.max_eval_positions]
    setup()
    arms = [a for a in args.arms.split(",") if a]
    tasks = [{"regime": reg, "boot": r, "arms": arms} for reg in args.regimes.split(",") for r in range(args.boots)]
    log(f"{len(tasks)} tasks, arms {arms}, {args.workers} workers")
    t0 = time.time()
    pool = mp.get_context("fork").Pool(args.workers) if args.workers > 1 else None
    it = pool.imap_unordered(run_task, tasks) if pool else map(run_task, tasks)
    results = []
    for k, res in enumerate(it, 1):
        results.append(res)
        if k % max(1, len(tasks) // 10) == 0 or k == len(tasks):
            log(f"  {k}/{len(tasks)} ({time.time() - t0:.0f}s, last {res['seconds']}s, rss {res['rss_mb']:.0f} MB)")
    if pool:
        pool.close()
        pool.join()
    blob = {}
    for reg in {t["regime"] for t in tasks}:
        rs = sorted([x for x in results if x["regime"] == reg], key=lambda x: x["boot"])
        blob[f"{reg}|boots"] = np.asarray([x["boot"] for x in rs])
        for a in arms:
            for key in rs[0]["arms"][a]:
                blob[f"{reg}|{a}|{key}"] = np.stack([np.asarray(x["arms"][a][key]) for x in rs])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "scores.npz", **blob)
    peak = {"seconds": round(time.time() - t0, 1),
            "main_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "children_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
    (args.out / "run.json").write_text(json.dumps({"argv": sys.argv, "peak": peak}, indent=1))
    log(f"run done in {peak['seconds']}s; peak main {peak['main_mb']:.0f} MB, child {peak['children_mb']:.0f} MB")


# ====================================================================== analysis

def load_scores(out: Path) -> dict:
    with np.load(out / "scores.npz") as z:
        return {k: z[k] for k in z.files}


def verify_picks(sc: dict, r: Path) -> list[dict]:
    """Our refit picks vs part 1's R3 (boot) and part 2 / converged R3 (boot800) stored picks."""
    checks = []
    stored: dict = {}   # (regime, unit, arm, bank_arm) -> picks
    r3 = r / "stages" / "r3.json"
    if r3.exists():
        for u in json.loads(r3.read_text())["results"]:
            if u["regime"] == "turn_start" and u["key"] == "boot":
                for a, v in u["arms"].items():
                    for ba, p in v["picks"].items():
                        stored[("boot", u["unit"], a, ba, "part1 R3")] = p
    for src, path in (("part2 R3", r.parent / "r-graph" / "results.jsonl"),
                      ("converged R3", r.parent / "r5" / "r3-converged" / "results.jsonl")):
        if path.exists():
            for line in path.read_text().splitlines():
                u = json.loads(line)
                if u.get("test") == "r3" and u.get("key") == "boot800":
                    for a, v in u["arms"].items():
                        for ba, p in v.get("picks", {}).items():
                            stored[("boot800", u["unit"], a, ba, src)] = p
    for (reg, unit, a, ba, src), p in sorted(stored.items(), key=str):
        key = f"{reg}|{a}|picks|{ba}"
        if key not in sc:
            continue
        boots = list(sc[f"{reg}|boots"])
        if unit not in boots:
            continue
        ours = sc[key][boots.index(unit)]
        n = len(ours)
        p = np.asarray(p)[:n]
        checks.append({"source": src, "regime": reg, "unit": int(unit), "arm": a, "bank_arm": ba,
                       "match": int((ours == p).sum()), "n": n})
    return checks


def positions_of(bank: dict, n: int | None = None):
    pos = bank["positions"] if n is None else bank["positions"][:n]
    return [(p["cand_start"], len(p["offered"]), p["board"]) for p in pos]


def board_ci(values_by_pos: list[np.ndarray], boards: np.ndarray, stat, rounds: int = 1000, seed: int = 0):
    """95% bootstrap CI over eval boards of stat(concatenated per-position values)."""
    rng = np.random.default_rng([SEED, 99, seed])
    ub, inv = np.unique(boards, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(ub))]
    stats = []
    for _ in range(rounds):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([groups[k] for k in pick])
        vals = np.concatenate([values_by_pos[i] for i in idx])
        if len(vals):
            stats.append(stat(vals))
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


def prop1(sc: dict, pos, regime: str, kind: str, ba: str, arms) -> dict:
    var = {}
    for a in arms:
        S = sc[f"{regime}|{a}|{kind}|{ba}"]
        var[a] = [pair_diff_variances(S[:, s:s + m])[2] for s, m, _ in pos]
    boards = np.asarray([b for _, _, b in pos])
    out = {}
    for A, B in PAIRS:
        if A not in var or B not in var:
            continue
        keep = [(var[A][i] > DEGENERATE) | (var[B][i] > DEGENERATE) for i in range(len(pos))]
        le = [(var[A][i] <= var[B][i])[keep[i]].astype(float) for i in range(len(pos))]
        lr = [np.log(np.maximum(var[A][i], 1e-300) / np.maximum(var[B][i], 1e-300))[keep[i]] for i in range(len(pos))]
        both = [((var[A][i] > DEGENERATE) & (var[B][i] > DEGENERATE))[keep[i]] for i in range(len(pos))]
        all_le, all_lr, all_both = np.concatenate(le), np.concatenate(lr), np.concatenate(both)
        pos_frac = np.asarray([x.mean() for x in le if len(x)])
        out[f"{A} vs {B}"] = {
            "pairs": int(len(all_le)), "degenerate_pairs": int(sum((~k).sum() for k in keep)),
            "frac_le": float(all_le.mean()), "frac_le_ci": board_ci(le, boards, np.mean, seed=1),
            "median_ratio": float(np.exp(np.median(all_lr))),
            "median_ratio_ci": [float(np.exp(x)) for x in board_ci(lr, boards, np.median, seed=2)],
            "geomean_ratio": float(np.exp(all_lr[all_both].mean())) if all_both.any() else None,
            "pairs_zero_in_one_arm": int((~all_both).sum()),
            "frac_le_both_nonzero": float(all_le[all_both].mean()) if all_both.any() else None,
            "median_ratio_both_nonzero": float(np.exp(np.median(all_lr[all_both]))) if all_both.any() else None,
            "positions_all_le": int((pos_frac == 1.0).sum()), "positions": int(len(pos_frac)),
            "median_var": {A: float(np.median(np.concatenate(var[A]))), B: float(np.median(np.concatenate(var[B])))},
        }
    return out


def prop2_arm(sc: dict, pos, regime: str, ba: str, arm: str) -> dict:
    S = sc[f"{regime}|{arm}|decision|{ba}"]
    picks = sc[f"{regime}|{arm}|picks|{ba}"]
    obs_full = rb.pick_agreement_per_position(picks)
    rows = [top2_gap(S[:, s:s + m]) for s, m, _ in pos]
    # out-of-sample: top-2, mu, sigma from the even retrains; observed agreement of that pair on the odd ones
    oos = []
    for s, m, _ in pos:
        t = top2_gap(S[0::2, s:s + m])
        lo, hi = min(t["a"], t["b"]), max(t["a"], t["b"])
        odd = S[1::2, s:s + m]
        oos.append((t["pred"], binary_agreement(odd[:, lo] >= odd[:, hi])))
    for r, (pe, ob) in zip(rows, oos):
        r["pred_oos"], r["obs_top2_oos"] = pe, ob
    # consistency: the decision-score argmax reproduces the stored picks
    return {"rows": rows, "obs_full": obs_full}


def calibration(pred: np.ndarray, obs: np.ndarray, obs_full: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (pred >= lo) & (pred < hi)
        out.append({"bin": f"[{lo:.1f}, {min(hi, 1.0):.1f}]", "n": int(m.sum()),
                    "pred": float(pred[m].mean()) if m.any() else None,
                    "obs_top2": float(obs[m].mean()) if m.any() else None,
                    "obs_full": float(obs_full[m].mean()) if m.any() else None})
    return out


def corr(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def prop2(sc: dict, pos, regime: str, ba: str, arms) -> dict:
    per = {a: prop2_arm(sc, pos, regime, ba, a) for a in arms}
    out = {"arms": {}, "swap": {}}
    for a, d in per.items():
        rows = d["rows"]
        pred = np.asarray([x["pred"] for x in rows])
        obs = np.asarray([x["obs_top2"] for x in rows])
        full = d["obs_full"]
        mu = np.abs([x["mu"] for x in rows])
        sig = np.asarray([x["sigma"] for x in rows])
        z = np.asarray([x["abs_z"] for x in rows])
        z = np.where(np.isfinite(z), z, 1e6)   # sigma 0 (identical fits on the pair): effectively infinite
        p_emp = np.asarray([max(x["p_a"], 1 - x["p_a"]) for x in rows])
        p_norm = np.asarray([norm_cdf(min(x["abs_z"], 40.0)) for x in rows], float)
        out["arms"][a] = {
            "positions": len(rows), "degenerate": int((sig <= DEGENERATE).sum()),
            "top2_skipped_identical": int(sum(x["skipped_identical"] > 0 for x in rows)),
            "mean_pred": float(pred.mean()), "mean_obs_top2": float(obs.mean()), "mean_obs_full": float(full.mean()),
            "corr_pred_obs_top2": corr(pred, obs), "corr_pred_obs_full": corr(pred, full),
            "mae_pred_obs_top2": float(np.abs(pred - obs).mean()),
            "oos_mean_pred": float(np.mean([x["pred_oos"] for x in rows])),
            "oos_mean_obs_top2": float(np.mean([x["obs_top2_oos"] for x in rows])),
            "oos_corr": corr([x["pred_oos"] for x in rows], [x["obs_top2_oos"] for x in rows]),
            "oos_mae": float(np.mean([abs(x["pred_oos"] - x["obs_top2_oos"]) for x in rows])),
            "median_abs_mu": float(np.median(mu)), "median_sigma": float(np.median(sig)),
            "median_abs_z": float(np.median(z)),
            "mean_majority_share_emp": float(p_emp.mean()), "mean_majority_share_normal": float(p_norm.mean()),
            "calibration": calibration(pred, obs, full),
        }
        out["arms"][a]["_mu"], out["arms"][a]["_sigma"] = mu, sig
    # mu / sigma swap: predicted agreement with one arm's |mu| and the other's sigma (per position)
    for A, B in PAIRS:
        if A not in per or B not in per:
            continue
        mA, sA = out["arms"][A]["_mu"], out["arms"][A]["_sigma"]
        mB, sB = out["arms"][B]["_mu"], out["arms"][B]["_sigma"]
        out["swap"][f"{A} vs {B}"] = {
            f"mu_{A}/sigma_{A}": float(predicted_agreement(mA, sA).mean()),
            f"mu_{A}/sigma_{B}": float(predicted_agreement(mA, sB).mean()),
            f"mu_{B}/sigma_{A}": float(predicted_agreement(mB, sA).mean()),
            f"mu_{B}/sigma_{B}": float(predicted_agreement(mB, sB).mean()),
            "frac_pos_sigma_A_le_B": float((sA <= sB).mean()), "frac_pos_mu_A_ge_B": float((mA >= mB).mean()),
        }
    pooled_pred = np.concatenate([[x["pred"] for x in per[a]["rows"]] for a in per])
    pooled_obs = np.concatenate([[x["obs_top2"] for x in per[a]["rows"]] for a in per])
    pooled_full = np.concatenate([per[a]["obs_full"] for a in per])
    out["pooled"] = {"corr_pred_obs_top2": corr(pooled_pred, pooled_obs),
                     "corr_pred_obs_full": corr(pooled_pred, pooled_full),
                     "calibration": calibration(pooled_pred, pooled_obs, pooled_full)}
    for a in out["arms"]:
        del out["arms"][a]["_mu"], out["arms"][a]["_sigma"]
    return out


def analyse(sc: dict, r: Path) -> dict:
    rb.load_state(r, need_flat=False)
    bank = rb.State.banks["eval"]
    res = {"checks": verify_picks(sc, r), "regimes": {}}
    for reg in REGIMES:
        if f"{reg}|boots" not in sc:
            continue
        arms = [a for a in ARMS if f"{reg}|{a}|decision|as_is" in sc]
        npos = sc[f"{reg}|{arms[0]}|picks|as_is"].shape[1]
        pos = positions_of(bank, npos)
        # the decision score's first argmax reproduces our stored picks
        for a in arms:
            for ba in rb.BANK_ARMS:
                S, P = sc[f"{reg}|{a}|decision|{ba}"], sc[f"{reg}|{a}|picks|{ba}"]
                re = np.stack([[bank["positions"][i]["offered"][int(np.argmax(S[k, s:s + m]))]
                                for i, (s, m, _) in enumerate(pos)] for k in range(len(S))])
                if not np.array_equal(re, P):
                    res.setdefault("argmax_mismatch", []).append(f"{reg}|{a}|{ba}")
        res["regimes"][reg] = {"retrains": int(len(sc[f"{reg}|boots"])), "positions": len(pos), "bank_arms": {}}
        for ba in rb.BANK_ARMS:
            res["regimes"][reg]["bank_arms"][ba] = {
                "prop1": {k: prop1(sc, pos, reg, k, ba, arms) for k in KINDS},
                "prop2": prop2(sc, pos, reg, ba, arms)}
    return res


# ====================================================================== report

def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def write_report(out: Path, res: dict, run_info: dict) -> None:
    L = ["# Theory check: Propositions 1 and 2 on the flat models (2026-12-01)", "",
         "Checks `docs/benchmarks/state-compression-theory-2026-12-01.md` Props 1–2 empirically. Development data; "
         "eval bank base-p100-n64 (100 positions); turn-start regime; part 1's fitters (`compression_robustness`).", "",
         "- `boot`: 50 board-bootstrap retrains on all bbb train games (part 1 R3 seeds). "
         "`boot800`: 50 board-bootstrap retrains of part 2's fixed 800-game subset (part 2 seeds; units 0–5 = converged R3's).",
         "- Scores: `decision` = logit of the weighted mean afterstate win probability (monotone in what the bot argmaxes, "
         "same first-argmax pick); `linear` = weighted mean afterstate logit (exactly wᵀx̄, Prop 1's object). "
         "Both are win-logit scales, comparable across arms.",
         "- `pls_d2_fixP` (diagnostic): PLS-d2 with P fitted once on the regime's unweighted data and held FIXED across "
         "retrains (Prop 1's assumption); `pls_d2` re-fits P in every bootstrap (part 1).",
         "- Prop 1 pairs: every within-position option pair; pairs with zero variance in both arms (identical options) "
         "are dropped. CIs: 95% bootstrap over eval boards (1000).",
         "- Prop 2: per position, the top-2 options by mean decision score; μ, σ = mean, sd of their gap over retrains; "
         "predicted agreement 1 − 2Φ(|μ|/σ)Φ(−|μ|/σ). Observed: pairwise agreement over retrain pairs of the "
         "restricted top-2 choice (`obs top2`) and of the full pick (`obs full`, part 1's metric).", ""]
    if run_info:
        L += [f"Run: {run_info['peak']['seconds']:.0f}s, peak RSS main {run_info['peak']['main_mb']:.0f} MB / "
              f"child {run_info['peak']['children_mb']:.0f} MB.", ""]
    L += ["## Checks", ""]
    by: dict = {}
    for c in res["checks"]:
        k = (c["source"], c["regime"], c["arm"])
        m, n, u = by.get(k, (0, 0, set()))
        by[k] = (m + c["match"], n + c["n"], u | {c["unit"]})
    for (src, reg, a), (m, n, u) in sorted(by.items()):
        L.append(f"- pick reproduction vs {src} ({reg}, {a}, {len(u)} units × 2 bank arms): {m}/{n} picks equal")
    L.append(f"- decision-score argmax reproduces stored picks: "
             f"{'all' if not res.get('argmax_mismatch') else 'MISMATCH ' + str(res['argmax_mismatch'])}")
    L.append("")
    for reg, R in res["regimes"].items():
        L += [f"## Regime `{reg}` ({R['retrains']} retrains, {R['positions']} positions)", ""]
        for ba, B in R["bank_arms"].items():
            L += [f"### Prop 1 ({ba}): Var over retrains of within-position score differences", "",
                  "| score | pair A vs B | pairs | frac Var(A) ≤ Var(B) [CI] | median Var(A)/Var(B) [CI] | geomean ratio (both Var>0) | "
                  "positions with all pairs ≤ | median Var A / B | pairs Var=0 in one arm | frac ≤ / median ratio, both Var>0 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for kind, P in B["prop1"].items():
                for name, d in P.items():
                    A, Bn = name.split(" vs ")
                    L.append(f"| {kind} | {name} | {d['pairs']} | {f(d['frac_le'])} [{f(d['frac_le_ci'][0])}, "
                             f"{f(d['frac_le_ci'][1])}] | {f(d['median_ratio'])} [{f(d['median_ratio_ci'][0])}, "
                             f"{f(d['median_ratio_ci'][1])}] | {f(d['geomean_ratio'])} | "
                             f"{d['positions_all_le']}/{d['positions']} | "
                             f"{d['median_var'][A]:.2e} / {d['median_var'][Bn]:.2e} | {d['pairs_zero_in_one_arm']} | "
                             f"{f(d['frac_le_both_nonzero'])} / {f(d['median_ratio_both_nonzero'])} |")
            P2 = B["prop2"]
            L += ["", f"### Prop 2 ({ba}): predicted vs observed agreement", "",
                  "| arm | mean pred | mean obs top2 | mean obs full | corr(pred, top2) | corr(pred, full) | "
                  "MAE top2 | majority share emp / normal | median abs mu | median sigma | median abs mu/sigma | "
                  "sigma=0 / runner-up skipped identical |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for a, d in P2["arms"].items():
                L.append(f"| {a} | {f(d['mean_pred'])} | {f(d['mean_obs_top2'])} | {f(d['mean_obs_full'])} | "
                         f"{f(d['corr_pred_obs_top2'])} | {f(d['corr_pred_obs_full'])} | {f(d['mae_pred_obs_top2'])} | "
                         f"{f(d['mean_majority_share_emp'])} / {f(d['mean_majority_share_normal'])} | "
                         f"{d['median_abs_mu']:.4f} | {d['median_sigma']:.4f} | {f(d['median_abs_z'], 2)} | "
                         f"{d['degenerate']} / {d['top2_skipped_identical']} |")
            L += ["", "Out-of-sample (μ, σ and the top-2 pair from the 25 even retrains; agreement observed on the 25 odd ones):", "",
                  "| arm | mean pred | mean obs top2 | corr | MAE |", "|---|---|---|---|---|"]
            for a, d in P2["arms"].items():
                L.append(f"| {a} | {f(d['oos_mean_pred'])} | {f(d['oos_mean_obs_top2'])} | {f(d['oos_corr'])} | "
                         f"{f(d['oos_mae'])} |")
            L += ["", "Calibration bins (by predicted; n / mean pred / mean obs top2 / mean obs full):", "",
                  "| arm | " + " | ".join(c["bin"] for c in P2["pooled"]["calibration"]) + " |",
                  "|---|" + "---|" * len(P2["pooled"]["calibration"])]
            for a, d in list(P2["arms"].items()) + [("pooled", P2["pooled"])]:
                L.append(f"| {a} | " + " | ".join(
                    f"{c['n']} / {f(c['pred'], 2)} / {f(c['obs_top2'], 2)} / {f(c['obs_full'], 2)}"
                    for c in d["calibration"]) + " |")
            L += [f"", f"Pooled corr(pred, obs top2) {f(P2['pooled']['corr_pred_obs_top2'])}, "
                  f"corr(pred, obs full) {f(P2['pooled']['corr_pred_obs_full'])}.", "",
                  "μ/σ swap (mean predicted agreement with one arm's |μ| and the other's σ, per position):", "",
                  "| pair A vs B | μA/σA | μA/σB | μB/σA | μB/σB | frac pos σA ≤ σB | frac pos abs μA ≥ abs μB |",
                  "|---|---|---|---|---|---|---|"]
            for name, d in P2["swap"].items():
                v = list(d.values())
                L.append(f"| {name} | {f(v[0])} | {f(v[1])} | {f(v[2])} | {f(v[3])} | {f(v[4])} | {f(v[5])} |")
            L.append("")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


def report(args, log) -> None:
    sc = load_scores(args.out)
    res = analyse(sc, args.r)
    run_info = json.loads((args.out / "run.json").read_text()) if (args.out / "run.json").exists() else {}
    res["run"] = run_info
    (args.out / "report.json").write_text(json.dumps(res, indent=1, allow_nan=False,
                                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_report(args.out, res, run_info)
    log(f"report -> {args.out / 'REPORT.md'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("run", "report", "all"))
    ap.add_argument("--r", type=Path, required=True, help="part 1 output (cache/, stages/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--boots", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-eval-positions", type=int, default=None, help="smoke only")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    logf = (args.out / "run.log").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if args.stage in ("run", "all"):
        run(args, log)
    if args.stage in ("report", "all"):
        report(args, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
