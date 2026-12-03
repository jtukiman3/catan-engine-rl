"""Offline scoring of trade rules on the labelled trade bank (catan_engine.trade_bank).

Labels. For point s, branch a, seat j and seed k: ``win_j(a, k)`` (1 if j won the play-out), VP after
+5/+10/+15 rounds. ``dW_j(a) = mean_k[win_j(a,k) - win_j(base,k)]`` (paired over the K common-random-number
seeds; baseline = reject / no offer). Truncated play-outs (no winner) count as nobody winning and are
reported separately, so sum_j W_j(a) = 1 - P(truncated | a).

Objective of a rule R: ``J(R) = mean_s dW_self(R(s))``; ``regret(R) = mean_s[max_a dW_self(a) - dW_self(R(s))]``
(over the labelled alternatives, baseline included; the max of noisy means is biased upward, equally for
every rule). Proposer rules are scored on proposal points, acceptor rules on response points.
Confidence intervals: bootstrap over boards (map, board index), dev and holdout separately. Boards reserved
for the gold set are excluded from those tables unless ``--include-gold`` is supplied.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trade_bank import GOLD_BOARDS, load_layouts, load_points, point_view
from .trade_rules import (PHASES, RuleContext, acceptor_rules, load_fitted, proposer_rules, swap_features)
from .trader import offer_key

BOOT = 1000


# --------------------------------------------------------------------------- labels

def load_labels(path: Path) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in item:
            out[item["id"]] = item
    return out


class Labelled:
    """Per point: arrays [branch][k][seat] of win indicators and VP at the horizons."""

    def __init__(self, point: dict, label: dict, target: str = "win"):
        if target not in ("win", "v6", "v10"):
            raise ValueError(f"unknown label target: {target}")
        self.point, self.label = point, label
        self.target = target
        self.n = len(point["public_vp"])
        self.seat = point["seat"]
        self.base = point["baseline"]
        self.win, self.vp10, self.vp5, self.vp15, self.trunc = {}, {}, {}, {}, {}
        for bid, runs in label["branches"].items():
            values = []
            for r in runs:
                exact = not r.get(f"stopped_{target}", r.get("stopped", True))
                if target == "win" or exact:
                    values.append([1.0 if r["w"] == j else 0.0 for j in range(self.n)])
                else:
                    values.append(r[target])
            self.win[bid] = np.asarray(values, dtype=float)
            self.vp10[bid] = np.array([r["vp10"] for r in runs], dtype=float)
            self.vp5[bid] = np.array([r["vp5"] for r in runs], dtype=float)
            self.vp15[bid] = np.array([r["vp15"] for r in runs], dtype=float)
            self.trunc[bid] = np.array([1.0 if r["tr"] else 0.0 for r in runs])
        self.k = len(next(iter(label["branches"].values())))

    def branches(self) -> list[str]:
        return list(self.win)

    def dW(self, bid: str, seat: int | None = None) -> float:
        seat = self.seat if seat is None else seat
        if bid not in self.win:
            return float("nan")
        return float(np.mean(self.win[bid][:, seat] - self.win[self.base][:, seat]))

    def dVP(self, bid: str, seat: int | None = None, horizon: int = 10) -> float:
        seat = self.seat if seat is None else seat
        arr = {5: self.vp5, 10: self.vp10, 15: self.vp15}[horizon]
        if bid not in arr:
            return float("nan")
        return float(np.mean(arr[bid][:, seat] - arr[self.base][:, seat]))

    def paired_unpaired_var(self, bid: str, which: str = "win") -> tuple[float, float]:
        arr = self.win if which == "win" else self.vp15 if which == "vp15" else self.vp10
        a, b = arr[bid][:, self.seat], arr[self.base][:, self.seat]
        paired = np.var(a - b, ddof=1) / self.k
        unpaired = (np.var(a, ddof=1) + np.var(b, ddof=1)) / self.k
        return float(paired), float(unpaired)

    def paired_se(self, bid: str, seat: int | None = None, which: str = "win") -> float:
        seat = self.seat if seat is None else seat
        arr = self.win if which == "win" else self.vp15 if which == "vp15" else self.vp10
        if self.k < 2:
            return float("nan")
        return float(np.sqrt(np.var(arr[bid][:, seat] - arr[self.base][:, seat], ddof=1) / self.k))


def cluster_ci(values: list[float], clusters: list, weights: list[float] | None = None,
               seed: int = 0) -> tuple[float, float, float]:
    """(Weighted) mean and board-clustered bootstrap 95% CI."""
    vals = np.array(values, dtype=float)
    wts = np.ones(len(vals)) if weights is None else np.array(weights, dtype=float)
    ok = ~np.isnan(vals)
    vals, wts = vals[ok], wts[ok]
    cl = [c for c, keep in zip(clusters, ok) if keep]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    groups = defaultdict(lambda: [0.0, 0.0])
    for v, w, c in zip(vals, wts, cl):
        groups[c][0] += w * v
        groups[c][1] += w
    keys = list(groups)
    sums = np.array([groups[c][0] for c in keys])
    counts = np.array([groups[c][1] for c in keys])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(BOOT, len(keys)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(sums.sum() / counts.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cluster_bootstrap(values: list[float], clusters: list, weights: list[float] | None = None,
                      seed: int = 0) -> tuple[float, np.ndarray]:
    """Weighted mean and its board-clustered bootstrap draws."""
    vals = np.asarray(values, dtype=float)
    wts = np.ones(len(vals)) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(vals)
    groups = defaultdict(lambda: [0.0, 0.0])
    for value, weight, cluster in zip(vals[ok], wts[ok], [c for c, keep in zip(clusters, ok) if keep]):
        groups[cluster][0] += weight * value
        groups[cluster][1] += weight
    if not groups:
        return float("nan"), np.full(BOOT, np.nan)
    rows = np.asarray(list(groups.values()), dtype=float)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(rows), size=(BOOT, len(rows)))
    draws = rows[selected, 0].sum(1) / rows[selected, 1].sum(1)
    return float(rows[:, 0].sum() / rows[:, 1].sum()), draws


def two_sided_bootstrap_p(draws: np.ndarray) -> float:
    draws = np.asarray(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm step-down family-wise adjustment, retaining NaNs in place."""
    out = [float("nan")] * len(pvalues)
    order = sorted((float(p), i) for i, p in enumerate(pvalues) if math.isfinite(p))
    running = 0.0
    m = len(order)
    for rank, (pvalue, index) in enumerate(order):
        running = max(running, (m - rank) * pvalue)
        out[index] = min(1.0, running)
    return out


def wmean(values, weights) -> float:
    v, w = np.array(values, dtype=float), np.array(weights, dtype=float)
    return float((v * w).sum() / w.sum()) if len(v) else float("nan")


def fmt(ci) -> str:
    m, lo, hi = ci
    if math.isnan(m):
        return "n/a"
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


# --------------------------------------------------------------------------- rule choices

def choose_branch(pv_ctx: RuleContext, point: dict, rule, role: str) -> str:
    if role == "respond":
        pend = point["pending"]
        give, get = pend["receive"], pend["give"]   # acceptor's sides
        give = {r: k for r, k in give.items() if k}
        get = {r: k for r, k in get.items() if k}
        return "accept" if rule.accept(pv_ctx, give, get, pend["from"]) else "reject"
    offers = [(o["give"], o["receive"]) for o in point["offers"]]
    choice = rule.choose(pv_ctx, offers)
    if choice is None:
        return "none"
    give, receive, to = choice
    key = offer_key(give, receive)
    for o in point["offers"]:
        if offer_key(o["give"], o["receive"]) == key:
            return o["routes"].get(str(to), "unlabelled")
    return "unlabelled"


def rule_choices(items: list[Labelled], layouts: dict, fitted: dict | None,
                 extra_choices: dict | None = None) -> dict:
    """Choose each rule's branch once; choices depend on public state, never on label values."""
    out = {"propose": defaultdict(dict), "respond": defaultdict(dict)}
    registries = (("propose", proposer_rules(fitted)), ("respond", acceptor_rules(fitted)))
    for kind, rules in registries:
        for item in items:
            if item.point["kind"] != kind:
                continue
            ctx = RuleContext(point_view(item.point, layouts), fitted)
            for name, rule in rules.items():
                out[kind][name][item.point["id"]] = choose_branch(ctx, item.point, rule, kind)
    for kind, rules in (extra_choices or {}).items():
        if kind not in out:
            continue
        for name, selected in rules.items():
            out[kind][name].update(selected)
    return out


def rule_point_values(items: list[Labelled], layouts: dict, fitted: dict | None,
                      extra_choices: dict | None = None) -> dict:
    """Per-rule, per-point chosen-branch values used by scoring and surrogate checks."""
    choices = rule_choices(items, layouts, fitted, extra_choices)
    values = {"propose": defaultdict(dict), "respond": defaultdict(dict)}
    for item in items:
        kind, point_id = item.point["kind"], item.point["id"]
        for name, selected in choices[kind].items():
            branch = selected.get(point_id)
            values[kind][name][point_id] = item.dW(branch) if branch in item.win else float("nan")
    return values


# --------------------------------------------------------------------------- fitted lambda

FEATURES = ["const", "g_self", "g_partner", "g_partner_x_gap", "g_partner_x_leader", "mid", "late",
            "g_partner_x_mid", "g_partner_x_late"]


def regression_rows(items: list[Labelled]) -> list[tuple[dict, float, float, str, tuple]]:
    rows = []
    for it in items:
        p = it.point
        phase = p["public_phase"]
        for b in p["branches"]:
            if b["id"] in (p["baseline"],) or b["id"] not in it.win:
                continue
            f = b.get("features") or p["features"]
            x = swap_features(f["g_self"], f["g_partner"], f["gap"], f["partner_is_leader"], phase)
            rows.append((x, it.dW(b["id"]), it.dVP(b["id"]), p["split"], (p["map"], p["board_index"])))
    return rows


def fit_lambda(items: list[Labelled]) -> dict:
    rows = regression_rows(items)
    dev = [r for r in rows if r[3] == "dev"]
    hold = [r for r in rows if r[3] == "holdout"]
    if len(dev) < len(FEATURES) + 2:
        return {"coef": {}, "n_dev": len(dev), "note": "too few rows"}
    X = np.array([[r[0][f] for f in FEATURES] for r in dev])
    y = np.array([r[1] for r in dev])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    # board-clustered bootstrap SE of the coefficients
    clusters = defaultdict(list)
    for i, r in enumerate(dev):
        clusters[r[4]].append(i)
    keys = list(clusters)
    rng = np.random.default_rng(1)
    boots = []
    for _ in range(200):
        idx = [i for c in rng.integers(0, len(keys), len(keys)) for i in clusters[keys[c]]]
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        boots.append(b)
    se = np.std(np.array(boots), axis=0)
    coef = {f: float(v) for f, v in zip(FEATURES, beta)}
    out = {"coef": coef, "se": {f: float(v) for f, v in zip(FEATURES, se)}, "n_dev": len(dev), "n_holdout": len(hold)}
    for name, part in (("dev", dev), ("holdout", hold)):
        if not part:
            continue
        Xp = np.array([[r[0][f] for f in FEATURES] for r in part])
        yp = np.array([r[1] for r in part])
        pred = Xp @ beta
        mse, mse0 = float(np.mean((yp - pred) ** 2)), float(np.mean(yp ** 2))
        mse_mean = float(np.mean((yp - y.mean()) ** 2))
        out[f"{name}_mse"], out[f"{name}_mse_zero"], out[f"{name}_mse_devmean"] = mse, mse0, mse_mean
        out[f"{name}_r2_vs_zero"] = 1 - mse / mse0 if mse0 else float("nan")
    return out


def lambda_table(fitted: dict) -> list[str]:
    c = fitted.get("coef") or {}
    if not c or abs(c.get("g_self", 0)) < 1e-9:
        return ["(no fit)"]
    lines = ["| phase | partner standing | gap (partner − me) | λ = −β_partner/β_self |", "|---|---|---|---|"]
    for phase in PHASES:
        for leader in (False, True):
            for gap in (-3, 0, 2, 4):
                if leader and gap < 0:
                    continue
                bp = (c["g_partner"] + c["g_partner_x_gap"] * gap + c["g_partner_x_leader"] * leader
                      + c["g_partner_x_mid"] * (phase == "mid") + c["g_partner_x_late"] * (phase == "late"))
                lines.append(f"| {phase} | {'leader' if leader else 'not leader'} | {gap:+d} | {-bp / c['g_self']:+.2f} |")
    return lines


# --------------------------------------------------------------------------- report

def standing(vps: list[int], seat: int) -> str:
    top, bottom = max(vps), min(vps)
    if vps[seat] == top:
        return "leader"
    if vps[seat] == bottom:
        return "trailing"
    return "middle"


def score(bank: Path, labels_path: Path, out: Path | None, include_gold: bool = False,
          target: str | None = None, extra_choices: dict | None = None,
          point_ids: set[str] | None = None) -> str:
    points = {p["id"]: p for p in load_points(bank)}
    labels = load_labels(labels_path)
    if point_ids is not None:
        labels = {point_id: label for point_id, label in labels.items() if point_id in point_ids}
    layouts = load_layouts(bank)
    items = [Labelled(points[i], lab, target or lab.get("target", "win")) for i, lab in labels.items()
             if i in points and (point_ids is None or i in point_ids)
             and (include_gold or points[i]["board_index"] not in GOLD_BOARDS)]
    targets = sorted({item.target for item in items})
    target_note = f", target {','.join(targets) or target or 'win'}" if target or any("target" in lab for lab in labels.values()) else ""
    lines = [f"# Trade bank scores ({len(items)} labelled points, labels {labels_path.name}{target_note})", ""]
    by_kind = defaultdict(list)
    for it in items:
        by_kind[it.point["kind"]].append(it)
    lines.append("Points: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by_kind.items())) + "; per map: "
                 + ", ".join(f"{m} {sum(1 for it in items if it.point['map'] == m)}" for m in ("base", "ns", "fi")))
    secs = [lab.get("seconds", 0) for lab in labels.values()]
    playouts = sum(len(lab["branches"]) * lab["k"] for lab in labels.values())
    lines.append(f"Labelling cost: {sum(secs):.0f} worker-s for {playouts} play-outs "
                 f"({sum(secs) / max(1, playouts):.2f} s/play-out, {np.mean(secs):.1f} s/point)")
    trunc = np.mean([it.trunc[b].mean() for it in items for b in it.trunc])
    lines.append(f"Truncated play-outs: {trunc:.3%} (count as nobody winning)")
    lines.append("")

    # precision and variance reduction
    lines += ["## Precision of the paired labels", "",
              "| kind | label | mean per-point SE (paired) | SE if unpaired | variance ratio unpaired/paired |",
              "|---|---|---|---|---|"]
    for kind, its in sorted(by_kind.items()):
        for which in ("win", "vp10"):
            pv, uv = [], []
            for it in its:
                for b in it.branches():
                    if b == it.base:
                        continue
                    a, u = it.paired_unpaired_var(b, which)
                    pv.append(a)
                    uv.append(u)
            if pv:
                lines.append(f"| {kind} | {'ΔW_self' if which == 'win' else 'ΔVP@+10_self'} | "
                             f"{np.mean(np.sqrt(pv)):.3f} | {np.mean(np.sqrt(uv)):.3f} | {np.mean(uv) / max(1e-12, np.mean(pv)):.2f} |")
    rows = regression_rows(items)
    if len(rows) > 3:
        corr = np.corrcoef([r[1] for r in rows], [r[2] for r in rows])[0, 1]
        lines.append(f"\nCorrelation of ΔVP@+10 with ΔW_self over {len(rows)} (point, trade) rows: {corr:.3f}")
    lines.append("")

    # fitted lambda
    fitted = fit_lambda(items)
    (bank / "fitted_lambda.json").write_text(json.dumps(fitted, indent=1))
    lines += ["## Fitted λ (OLS of ΔW_self on ETB gains, dev split; holdout evaluated)", "",
              "Coefficients (board-bootstrap SE): " + ", ".join(
                  f"{k} {v:+.4f} ({fitted['se'][k]:.4f})" for k, v in fitted.get("coef", {}).items()),
              f"Rows dev {fitted.get('n_dev')}, holdout {fitted.get('n_holdout')}; "
              f"MSE dev {fitted.get('dev_mse', float('nan')):.4f} (zero {fitted.get('dev_mse_zero', float('nan')):.4f}); "
              f"holdout {fitted.get('holdout_mse', float('nan')):.4f} (zero {fitted.get('holdout_mse_zero', float('nan')):.4f}, "
              f"dev-mean {fitted.get('holdout_mse_devmean', float('nan')):.4f})", ""]
    lines += lambda_table(fitted) + [""]

    # rules
    rule_fit = fitted if fitted.get("coef") else None
    choices = rule_choices(items, layouts, rule_fit, extra_choices)
    point_values = rule_point_values(items, layouts, rule_fit, extra_choices)
    lines += ["## Rule scores", "",
              "J = mean ΔW_self of the chosen branch, weighted by each point's stratum weight (eligible decisions "
              "it stands for), so the means describe the decision population, not the balanced sample; "
              "Δ vs TTB paired per point; regret vs the best labelled branch; agree = chosen branch equals the "
              "branch the actual action produced; miss = chosen alternative not labelled (excluded). "
              "Unweighted J in the last column.", ""]
    summary = {}
    for kind in ("propose", "respond"):
        its = by_kind.get(kind, [])
        if not its:
            continue
        for split in ("dev", "holdout"):
            sub = [it for it in its if it.point["split"] == split]
            if not sub:
                continue
            holdout = split == "holdout"
            header = "| rule | J (ΔW_self) | J − J(TTB) |"
            divider = "|---|---|---|"
            if holdout:
                header += " bootstrap p | Holm p |"
                divider += "---|---|"
            header += " regret | ΔVP@+10 | agree | trade rate | miss | J unweighted |"
            divider += "---|---|---|---|---|---|"
            lines += [f"### {kind} points, {split} ({len(sub)})", "", header, divider]
            table_rows = []
            for name in choices[kind]:
                ch = choices[kind][name]
                vals, rel, reg, vps, agree, traded, cl, wt, miss = [], [], [], [], [], [], [], [], 0
                for it in sub:
                    b = ch.get(it.point["id"])
                    if b not in it.win:
                        miss += 1
                        continue
                    t = choices[kind]["ttb"][it.point["id"]]
                    best = max(it.dW(x) for x in it.branches())
                    value = point_values[kind][name][it.point["id"]]
                    vals.append(value)
                    rel.append(value - point_values[kind]["ttb"][it.point["id"]])
                    reg.append(best - it.dW(b))
                    vps.append(it.dVP(b))
                    agree.append(float(b == it.point["actual"]["branch"]))
                    traded.append(float(b != it.base))
                    cl.append((it.point["map"], it.point["board_index"]))
                    wt.append(it.point["weight"])
                j, d = cluster_ci(vals, cl, wt), cluster_ci(rel, cl, wt)
                summary[(kind, split, name)] = (j, d)
                pvalue = 1.0
                if holdout and name != "ttb":
                    _, draws = cluster_bootstrap(rel, cl, wt, seed=17)
                    pvalue = two_sided_bootstrap_p(draws)
                table_rows.append({"name": name, "j": j, "d": d, "p": pvalue, "reg": wmean(reg, wt),
                                   "vp": wmean(vps, wt), "agree": wmean(agree, wt),
                                   "traded": wmean(traded, wt), "miss": miss,
                                   "unweighted": float(np.mean(vals))})
            adjusted = holm_adjust([row["p"] for row in table_rows if row["name"] != "ttb"]) if holdout else []
            ai = 0
            for row in table_rows:
                extra = ""
                if holdout:
                    adj = 1.0 if row["name"] == "ttb" else adjusted[ai]
                    ai += row["name"] != "ttb"
                    mark = " *" if adj < .05 else ""
                    extra = f" {row['p']:.3f} | {adj:.3f}{mark} |"
                lines.append(f"| {row['name']} | {fmt(row['j'])} | {fmt(row['d'])} |{extra} "
                             f"{row['reg']:.4f} | {row['vp']:+.3f} | {row['agree']:.2f} | "
                             f"{row['traded']:.2f} | {row['miss']} | {row['unweighted']:+.4f} |")
            lines.append("")

    # pairing matrix (per seat per game, additive approximation, vs TTB/TTB)
    games = []
    for path in sorted(bank.glob("games-*.jsonl.gz")):
        import gzip
        with gzip.open(path, "rt") as handle:
            games.extend(json.loads(line) for line in handle)
    # eligible decisions per seat per game: the stratum weights of all bank points (labelled or not) sum to
    # the estimated number of eligible decisions (proposal windows with no possible trade excluded)
    all_points = list(points.values())
    freq = {}
    for kind in ("propose", "respond"):
        total = sum(p["weight"] for p in all_points if p["kind"] == kind)
        freq[kind] = total / max(1, sum(len(g["seats"]) for g in games))
    w_rel = {}
    for kind in ("propose", "respond"):
        for name in choices.get(kind, {}):
            num = den = 0.0
            for it in by_kind.get(kind, []):
                b = choices[kind][name].get(it.point["id"])
                t = choices[kind]["ttb"][it.point["id"]]
                if b in it.win and t in it.win:
                    num += it.point["weight"] * (it.dW(b) - it.dW(t))
                    den += it.point["weight"]
            w_rel[(kind, name)] = num / den if den else float("nan")
    lines += ["## Proposer × acceptor pairings (all splits)", "",
              f"Per seat per game ΔW vs TTB/TTB ≈ f_prop × ΔJ_prop + f_resp × ΔJ_resp, stratum-weighted ΔJ, "
              f"f_prop = {freq['propose']:.1f} proposal windows and f_resp = {freq['respond']:.1f} payable offers "
              "per seat per game (additive; ignores interactions between decisions).", ""]
    accs = list(choices.get("respond", {}))
    lines.append("| proposer \\ acceptor | " + " | ".join(accs) + " |")
    lines.append("|---" * (len(accs) + 1) + "|")
    for pname in choices.get("propose", {}):
        cells = [f"{freq['propose'] * w_rel[('propose', pname)] + freq['respond'] * w_rel[('respond', a)]:+.3f}"
                 for a in accs]
        lines.append(f"| {pname} | " + " | ".join(cells) + " |")
    lines.append("")

    # T1 accept direction check
    lines += ["## Method check: T1 refusals", ""]
    for lam in ("t1l05", "t1l10"):
        refused = [it for it in by_kind.get("respond", [])
                   if choices["respond"]["ttb"][it.point["id"]] == "accept" and choices["respond"][lam][it.point["id"]] == "reject"]
        ci = cluster_ci([it.dW("accept") for it in refused], [(it.point["map"], it.point["board_index"]) for it in refused])
        civp = cluster_ci([it.dVP("accept") for it in refused], [(it.point["map"], it.point["board_index"]) for it in refused])
        lines.append(f"- {lam}: refuses {len(refused)} offers TTB accepts; ΔW_self of accepting them {fmt(ci)}, "
                     f"ΔVP@+10 {fmt(civp)} (positive = refusing loses value, as round 1 found)")
    lines.append("")

    # race estimator calibration
    preds, outs = [], []
    for it in items:
        w = it.point["race_w_public"]
        for j in range(it.n):
            for k in range(it.k):
                preds.append(w[j])
                outs.append(it.win[it.base][k, j])
    preds, outs = np.array(preds), np.array(outs)
    if len(preds):
        brier = float(np.mean((preds - outs) ** 2))
        base_rate = float(np.mean(outs))
        brier0 = float(np.mean((base_rate - outs) ** 2))
        # VP-share heuristic for reference
        vpp, vpo = [], []
        for it in items:
            vps = np.array(it.point["public_vp"], dtype=float)
            vps[it.seat] = it.point["own_vp"]
            share = (vps + 1) ** 3 / ((vps + 1) ** 3).sum()
            for j in range(it.n):
                for k in range(it.k):
                    vpp.append(share[j])
                    vpo.append(it.win[it.base][k, j])
        brier_vp = float(np.mean((np.array(vpp) - np.array(vpo)) ** 2))
        lines += ["## Race estimator Ŵ calibration (baseline branch, every seat)", "",
                  f"Brier {brier:.4f}; constant base rate {brier0:.4f}; VP-share heuristic ((VP+1)^3 share) {brier_vp:.4f}", "",
                  "| Ŵ bin | n | mean Ŵ | observed win rate |", "|---|---|---|---|"]
        edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0001]
        for lo, hi in zip(edges, edges[1:]):
            m = (preds >= lo) & (preds < hi)
            if m.any():
                lines.append(f"| {lo:.2f}–{min(hi, 1):.2f} | {int(m.sum())} | {preds[m].mean():.3f} | {outs[m].mean():.3f} |")
        lines.append("")

    # executed trades
    lines += ["## Value of executed trades (trade vs the same moment with it refused, shared dice)", "",
              "Response points where the seat actually accepted (accept vs reject; after a reject the proposer "
              "stays free to trade with the remaining seats and to make its next offer). ΔW and ΔVP@+10 by role; "
              "stratum-weighted, board-clustered 95% CI; q25/q75 of unweighted per-point values.", ""]
    executed = [it for it in by_kind.get("respond", []) if it.point["actual"]["branch"] == "accept" and "accept" in it.win]

    def role_rows(sub, title):
        out = [f"**{title}** ({len(sub)} trades)", "", "| role | ΔW | ΔVP@+10 | q25..q75 ΔW |", "|---|---|---|---|"]
        for role in ("proposer", "acceptor", "non-party"):
            vals, vp, cl, wt = [], [], [], []
            for it in sub:
                prop, acc = it.point["pending"]["from"], it.seat
                seats = [prop] if role == "proposer" else [acc] if role == "acceptor" else \
                    [j for j in range(it.n) if j not in (prop, acc)]
                for j in seats:
                    vals.append(it.dW("accept", j))
                    vp.append(it.dVP("accept", j))
                    cl.append((it.point["map"], it.point["board_index"]))
                    wt.append(it.point["weight"])
            if vals:
                out.append(f"| {role} | {fmt(cluster_ci(vals, cl, wt))} | {fmt(cluster_ci(vp, cl, wt))} | "
                           f"{np.percentile(vals, 25):+.3f}..{np.percentile(vals, 75):+.3f} |")
        return out + [""]

    lines += role_rows(executed, "All executed trades")
    for phase in PHASES:
        lines += role_rows([it for it in executed if it.point["phase"] == phase], f"Phase {phase}")
    for st in ("leader", "middle", "trailing"):
        sub = [it for it in executed if standing(it.point["oracle_true_vp"], it.point["pending"]["from"]) == st]
        lines += role_rows(sub, f"Proposer is {st} (true VP)")
    for st in ("leader", "middle", "trailing"):
        sub = [it for it in executed if standing(it.point["oracle_true_vp"], it.seat) == st]
        lines += role_rows(sub, f"Acceptor is {st} (true VP)")
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text)
    return text


def _ratio_ci(a, b, clusters, seed=0):
    """Ratio of means and board-clustered bootstrap interval."""
    groups = defaultdict(lambda: [[], []])
    for av, bv, cluster in zip(a, b, clusters):
        if not (math.isnan(av) or math.isnan(bv)):
            groups[cluster][0].append(av)
            groups[cluster][1].append(bv)
    if not groups:
        return float("nan"), float("nan"), float("nan")
    keys = list(groups)
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(BOOT):
        selected = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        aa = [v for key in selected for v in groups[key][0]]
        bb = [v for key in selected for v in groups[key][1]]
        ratios.append(np.mean(aa) / max(1e-15, np.mean(bb)))
    ratio = np.mean(a) / max(1e-15, np.mean(b))
    return float(ratio), float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def crn_compare(bank: Path, a_path: Path, b_path: Path, out: Path | None) -> str:
    points = {p["id"]: p for p in load_points(bank)}
    la, lb = load_labels(a_path), load_labels(b_path)
    common = sorted(set(points) & set(la) & set(lb))
    pairs = [(Labelled(points[pid], la[pid]), Labelled(points[pid], lb[pid])) for pid in common]
    lines = [f"# CRN comparison ({len(pairs)} common points)", "",
             "| kind | label | paired var A | paired var B | A/B (board-bootstrap 95% CI) | unpaired/paired A | unpaired/paired B |",
             "|---|---|---|---|---|---|---|"]
    for kind in ("propose", "respond"):
        for which, title in (("win", "ΔW_self"), ("vp15", "ΔVP@+15_self")):
            ap, bp, au, bu, clusters = [], [], [], [], []
            d_a, d_b = [], []
            for ia, ib in pairs:
                if ia.point["kind"] != kind:
                    continue
                for bid in sorted(set(ia.branches()) & set(ib.branches())):
                    if bid == ia.base:
                        continue
                    pav, uav = ia.paired_unpaired_var(bid, which)
                    pbv, ubv = ib.paired_unpaired_var(bid, which)
                    ap.append(pav); bp.append(pbv); au.append(uav); bu.append(ubv)
                    clusters.append((ia.point["map"], ia.point["board_index"]))
                    if which == "win":
                        d_a.append(ia.dW(bid)); d_b.append(ib.dW(bid))
            if not ap:
                continue
            ratio = _ratio_ci(ap, bp, clusters)
            lines.append(f"| {kind} | {title} | {np.mean(ap):.6f} | {np.mean(bp):.6f} | "
                         f"{ratio[0]:.3f} [{ratio[1]:.3f}, {ratio[2]:.3f}] | "
                         f"{np.mean(au) / max(1e-15, np.mean(ap)):.3f} | "
                         f"{np.mean(bu) / max(1e-15, np.mean(bp)):.3f} |")
            if which == "win":
                diff = cluster_ci([x - y for x, y in zip(d_a, d_b)], clusters)
                lines += ["", f"Mean branch ΔW_self ({kind}): A {np.mean(d_a):+.4f}, B {np.mean(d_b):+.4f}; "
                          f"paired A−B {fmt(diff)}.", ""]
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text)
    return text


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_score")
    sub = parser.add_subparsers(dest="command")
    compare = sub.add_parser("crn-compare")
    compare.add_argument("--a", required=True)
    compare.add_argument("--b", required=True)
    compare.add_argument("--bank", required=True)
    compare.add_argument("--out", default="")
    parser.add_argument("--bank")
    parser.add_argument("--labels")
    parser.add_argument("--out", default="")
    parser.add_argument("--include-gold", action="store_true")
    parser.add_argument("--target", choices=("win", "v6", "v10"), default=None,
                        help="label target; omitted uses each record's target field (default win)")
    args = parser.parse_args(argv)
    if args.command == "crn-compare":
        print(crn_compare(Path(args.bank), Path(args.a), Path(args.b), Path(args.out) if args.out else None))
    else:
        if not args.bank or not args.labels:
            parser.error("--bank and --labels are required")
        print(score(Path(args.bank), Path(args.labels), Path(args.out) if args.out else None,
                    args.include_gold, args.target))


if __name__ == "__main__":
    main()
