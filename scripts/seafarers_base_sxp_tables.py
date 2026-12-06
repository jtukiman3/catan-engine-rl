"""Tables + companion JSON for docs/benchmarks/seafarers-base-sxp-2026-12-05.md (Studies F1-F3).

    PYTHONPATH=src python scripts/seafarers_base_sxp_tables.py RESULTS_DIR --out TABLES.md --json OUT.json

Reads, per study tag (f1-ns4p, f2-ns4p, f3-base4p), ``RESULTS_DIR/decouple-<tag>/decouple.json`` (``measure
decouple --luck``) and ``RESULTS_DIR/factorial-<tag>/summary.json`` (``setup_play_factorial analyze``). Every table
states its games / seat-games and shows plain win rates next to luck-adjusted Elo.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ELO = 400 / math.log(10)
STUDIES = {"f1-ns4p": "F1 New Shores 4p, S x P", "f2-ns4p": "F2 New Shores 4p, setup ingredient ablation (P = room)",
           "f3-base4p": "F3 Base 4p, S x P"}


def f(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(c, d=1, scale=1.0, sign=True):
    if not c:
        return ""
    return f" [{f(c[0] * scale, d, sign)}, {f(c[1] * scale, d, sign)}]"


def est(block, d=0, scale=1.0):
    """'point [lo, hi]' of a decouple {point, ci95} block."""
    return f(block["point"] * scale, d) + ci(block.get("ci95"), d, scale)


def short(policy):
    return policy.rpartition(":")[2].partition("_")[2]


def cell_of(policy, fm):
    return tuple(fm[policy])


def study_tables(tag, R):
    dec = json.loads((R / f"decouple-{tag}" / "decouple.json").read_text())
    run = dec["runs"][0]
    fac = json.loads((R / f"factorial-{tag}" / "summary.json").read_text())
    fm = json.loads((R / f"fm-{tag}.json").read_text())
    games, boards = run["games"], run["boards"]
    seat_games = games * 4
    E, CI = fac["estimates"], (fac["bootstrap"] or {}).get("ci95", {})
    S, P = fac["setups"], fac["plays"]
    fact = run["factorial"]
    vr = run["luck"]["variance_reduction"]
    out = {"tag": tag, "title": STUDIES[tag], "games": games, "boards": boards, "seat_games": seat_games,
           "luck": run["luck"], "decided_games": fac["decided_games"]}
    L = [f"### {STUDIES[tag]} ({games:,} games on {boards} boards = {seat_games:,} seat-games)", ""]
    # ---- cells
    sec = fac["secondaries"]
    theta = run["policies_theta"]
    L += [f"Cells ({games:,} games; each cell {seat_games // len(fm):,} seat-games). Raw win % = wins / seat-games; "
          "luck-adjusted strength = conditional-logit theta (luck pseudo-outcomes), centred, in Elo.", "",
          "| cell (S / P) | seat-games | raw win % | luck-adj. strength Elo [95%] | model win share % |",
          "|---|---|---|---|---|"]
    mean_theta = sum(v["point"] for v in theta.values()) / len(theta)
    cells = []
    for pol, (a, b) in fm.items():
        s, p = (a, b) if tag != "f2-ns4p" else (short(pol).split("__")[0], "room")
        key = f"{s},{p}"
        c = sec[key]
        t = theta[pol]
        cell = {"policy": pol, "S": s, "P": p, "factors": [a, b], "seat_games": c["seat_games"],
                "raw_win_rate": c["win_rate"], "theta_logodds": t["point"] - mean_theta,
                "theta_ci95": None if not t.get("ci95") else [x - mean_theta for x in t["ci95"]],
                "model_share": E.get(f"share[{s},{p}]"), "metrics": c}
        cells.append(cell)
        L.append(f"| {s} / {p} | {c['seat_games']} | {f(100 * c['win_rate'], 1, False)} | "
                 f"{f((t['point'] - mean_theta) * ELO, 0)}{ci(cell['theta_ci95'], 0, ELO)} | "
                 f"{f(100 * E.get(f'share[{s},{p}]', float('nan')), 1, False)} |")
    out["cells"] = cells
    # ---- main effects (luck-adjusted, decouple factor map) next to raw win rates and the model pp
    names = fact["S_levels"], fact["P_levels"]
    out["factor_levels"] = {"S": names[0], "P": names[1]}
    raw_level = {}
    for c in cells:
        for k, lvl in (("S", c["factors"][0]), ("P", c["factors"][1])):
            raw_level.setdefault((k, lvl), []).append(c["raw_win_rate"])
    raw_level = {k: sum(v) / len(v) for k, v in raw_level.items()}
    L += ["", f"Main effects ({games:,} games). Raw win % per level = mean of its cells' raw win rates "
          f"({seat_games // len(names[0] if names[0] else [1]):,} seat-games per S level); "
          f"luck-adjusted Elo and equal-table win share (AME_sym) from `measure decouple --luck` "
          f"(board bootstrap 2000; variance reduction vs raw outcomes {f(vr.get('theta_median'), 2, False)}x).", "",
          "| factor: b vs a | raw win % a -> b | raw diff pp | luck-adj. Elo (b - a) [95%] | luck-adj. win share pp [95%] |",
          "|---|---|---|---|---|"]
    mains = []
    for m in fact["main_effects"]:
        a, b = m["a"], m["b"]
        ra, rb = raw_level[(m["factor"], a)], raw_level[(m["factor"], b)]
        neg = lambda blk: {"point": -blk["point"], "ci95": None if not blk.get("ci95") else [-blk["ci95"][1], -blk["ci95"][0]]}
        elo, ame = neg(m["elo"]), neg(m["ame_sym"])
        mains.append({"factor": m["factor"], "a": a, "b": b, "raw_a": ra, "raw_b": rb, "elo_b_minus_a": elo,
                      "ame_pp_b_minus_a": {"point": 100 * ame["point"],
                                           "ci95": None if not ame["ci95"] else [100 * x for x in ame["ci95"]]},
                      "simple": {p: {"elo_b_minus_a": neg(v["elo"])} for p, v in (m.get("simple") or {}).items()}})
        label = {"S": "weights", "P": "first-pick rule"}[m["factor"]] if tag == "f2-ns4p" else m["factor"]
        L.append(f"| {label}: {b} vs {a} | {f(100 * ra, 1, False)} -> {f(100 * rb, 1, False)} | "
                 f"{f(100 * (rb - ra), 1)} | {est(elo, 0)} | {est(ame, 1, 100)} |")
    out["main_effects"] = mains
    # simple effects: S gain under each P (decouple Elo + factorial raw-model pp)
    if len(names[1]) > 1 and tag != "f2-ns4p":
        L += ["", f"Setup gain under each play policy ({games:,} games; each S x P cell {seat_games // len(fm):,} "
              "seat-games): raw win % of the two cells, luck-adjusted Elo, model win-share pp (factorial).", "",
              "| S: b vs a | P | raw win % a -> b | luck-adj. Elo [95%] | model win share pp [95%] |",
              "|---|---|---|---|---|"]
        for m in mains:
            if m["factor"] != "S":
                continue
            a, b = m["a"], m["b"]
            for p in names[1]:
                ra, rb = sec[f"{a},{p}"]["win_rate"], sec[f"{b},{p}"]["win_rate"]
                key = f"S:{b}-{a}|P={p}:pp"
                sign = 1
                if key not in E:
                    key, sign = f"S:{a}-{b}|P={p}:pp", -1
                c2 = CI.get(key)
                pp = sign * E[key]
                c2 = None if not c2 else sorted([sign * c2[0], sign * c2[1]])
                L.append(f"| {b} vs {a} | {p} | {f(100 * ra, 1, False)} -> {f(100 * rb, 1, False)} | "
                         f"{est(m['simple'][p]['elo_b_minus_a'], 0)} | {f(pp, 1)}{ci(c2, 1)} |")
    # ---- interactions
    inter = []
    if fact["interactions"]:
        if tag == "f2-ns4p":
            L += ["", "(F2: S = weights v1 / v2, P = first-pick rule myopic / snake.)"]
        L += ["", f"Interaction contrasts ({games:,} games): (S gain under P2) - (S gain under P1). Raw = difference "
              "of raw win-rate gains; luck-adj. Elo from `decouple --luck`; model pp from the factorial win model "
              "(board bootstrap 2000).", "",
              "| S pair (b vs a) | P pair (P2 vs P1) | raw pp | luck-adj. Elo [95%] | luck-adj. log-odds [95%] | "
              "model pp [95%] |", "|---|---|---|---|---|---|"]
        for it in fact["interactions"]:
            (a, b), (p1, p2) = it["S"], it["P"]
            # decouple: (theta[a,p1]-theta[b,p1]) - (theta[a,p2]-theta[b,p2]) = gain(a over b) under p1 - under p2
            # = [gain(b over a) under p2] - [gain(b over a) under p1]
            elo, lo = it["elo"], it["logodds"]
            if tag == "f2-ns4p":
                ga = lambda w, r: [c for c in cells if c["factors"] == [w, r]][0]["raw_win_rate"]
                raw = (ga(b, p2) - ga(a, p2)) - (ga(b, p1) - ga(a, p1))
            else:
                raw = ((sec[f"{b},{p2}"]["win_rate"] - sec[f"{a},{p2}"]["win_rate"])
                       - (sec[f"{b},{p1}"]["win_rate"] - sec[f"{a},{p1}"]["win_rate"]))
            key = f"SxP:({b}-{a})x({p2}-{p1}):pp"
            mp, mc = E.get(key), CI.get(key)
            if mp is None:
                for kk, sg in ((f"SxP:({a}-{b})x({p2}-{p1}):pp", -1), (f"SxP:({b}-{a})x({p1}-{p2}):pp", -1),
                               (f"SxP:({a}-{b})x({p1}-{p2}):pp", 1)):
                    if kk in E:
                        mp = sg * E[kk]
                        mc = None if kk not in CI else sorted([sg * CI[kk][0], sg * CI[kk][1]])
                        break
            inter.append({"S": [a, b], "P": [p1, p2], "raw_pp": 100 * raw, "elo": elo, "logodds": lo,
                          "model_pp": mp, "model_pp_ci95": mc})
            L.append(f"| {b} vs {a} | {p2} vs {p1} | {f(100 * raw, 1)} | {est(elo, 0)} | {est(lo, 3)} | "
                     f"{f(mp, 1)}{ci(mc, 1)} |")
    out["interactions"] = inter
    # ---- variance shares
    comp = fact["components"]
    L += ["", f"Variance of cell strengths ({games:,} games): `decouple` luck-adjusted, debiased for sampling noise "
          "(position = seat-order component); factorial two-way ANOVA of the fitted (raw-outcome) cell log-odds, "
          "S / P / SxP only, board bootstrap 95%.", "",
          "| source | decouple debiased share | SD Elo | factorial ANOVA share [95%] |", "|---|---|---|---|"]
    shares = {}
    for src in ("S", "P", "SxP", "position"):
        c = comp.get(src)
        if c is None:
            continue
        fa = E.get(f"variance:{src}_share") if tag != "f2-ns4p" else None  # F2 factorial = one-factor design
        shares[src] = {"decouple_debiased": c["share_debiased"], "sd_elo_debiased": c["sd_elo_debiased"],
                       "factorial": fa, "factorial_ci95": CI.get(f"variance:{src}_share")}
        L.append(f"| {src} | {f(100 * c['share_debiased'], 1, False)}% | {f(c['sd_elo_debiased'], 0, False)} | "
                 + (f"{f(100 * fa, 1, False)}%{ci(CI.get(f'variance:{src}_share'), 1, 100, False)}"
                    if fa is not None else "-") + " |")
    out["variance_shares"] = shares
    # ---- per-seat (pick position)
    pp = fac["pick_positions"]
    pe, pc = pp["estimates"], pp["ci95"]
    pos_n = games
    L += ["", f"Win rate by setup pick position (0 = first pick, 3 = last pick / turn-around; {games:,} games, "
          f"{pos_n:,} seat-games per position, {pos_n // len(fm):,} per cell and position; fair share 25%). "
          "Raw rates, board bootstrap 95%.", "",
          "| position | all cells | " + " | ".join(f"{s} / {p}" for s in S for p in P) + " |",
          "|---" * (2 + len(S) * len(P)) + "|"]
    seats = {}
    for k in range(4):
        row = [f"{f(100 * pe[f'pos{k}:rate'], 1, False)}{ci(pc.get(f'pos{k}:rate'), 1, 100, False)}"]
        seats[k] = {"all": pe[f"pos{k}:rate"], "cells": {}}
        for s in S:
            for p in P:
                v = pe.get(f"pos{k}:rate[{s},{p}]")
                n = pp["seat_games"][f"pos{k}:[{s},{p}]"]
                seats[k]["cells"][f"{s},{p}"] = {"rate": v, "n": n}
                row.append(f"{f(None if v is None else 100 * v, 1, False)} (n={n})")
        L.append(f"| {k} | " + " | ".join(row) + " |")
    out["pick_positions"] = {"by_position": seats}
    # setup gain by position
    gains = []
    pairs = [(a, b) for i, a in enumerate(S) for b in S[i + 1:]]
    L += ["", f"Setup gain by pick position (raw win-rate difference b - a, pp, {games:,} games; pooled over P = "
          f"{pos_n // len(S):,} vs {pos_n // len(S):,} seat-games per position), board bootstrap 95%; "
          "opponent-adjusted = conditional logit with S x position (`decouple`), AME pp.", "",
          "| S: b vs a | position | " + " | ".join(f"P={p} raw pp" for p in P) + " | pooled raw pp [95%] |"
          + ("" if tag == "f2-ns4p" else " opponent-adj. pp [95%] |"), "|---" * (4 + len(P) - (tag == "f2-ns4p")) + "|"]
    adj = {}
    for g in run.get("position_gains", {}).get("gains", []):
        adj[(g["a"], g["b"], g["position"])] = g
    for a, b in pairs:
        for k in range(4):
            def gp(key_ab, key_ba):
                if key_ab in pe:
                    return -pe[key_ab], None if key_ab not in pc else sorted([-pc[key_ab][0], -pc[key_ab][1]])
                if key_ba in pe:
                    return pe[key_ba], pc.get(key_ba)
                return None, None
            percell = [gp(f"pos{k}:S:{a}-{b}|P={p}:pp", f"pos{k}:S:{b}-{a}|P={p}:pp")[0] for p in P]
            pooled, pci = gp(f"pos{k}:S:{a}-{b}:pp", f"pos{k}:S:{b}-{a}:pp")
            g = adj.get((a, b, k)) or adj.get((b, a, k))
            adj_txt, adj_val = "-", None
            if g is not None:
                am = g["adjusted"]["ame_sym"]
                sg = 1 if g["a"] == b else -1  # decouple reports a - b
                lo_hi = am.get("ci95")
                adj_val = {"point": 100 * sg * am["point"],
                           "ci95": None if not lo_hi else sorted([100 * sg * lo_hi[0], 100 * sg * lo_hi[1]])}
                adj_txt = f(adj_val["point"], 1) + ci(adj_val["ci95"], 1)
            gains.append({"a": a, "b": b, "position": k, "per_play_pp": dict(zip(P, percell)), "pooled_pp": pooled,
                          "pooled_ci95": pci, "opponent_adjusted_pp": adj_val})
            L.append(f"| {b} vs {a} | {k} | " + " | ".join(f(x, 1) for x in percell)
                     + f" | {f(pooled, 1)}{ci(pci, 1)} |" + ("" if tag == "f2-ns4p" else f" {adj_txt} |"))
    out["pick_positions"]["setup_gain"] = gains
    out["pick_positions"]["wald"] = run.get("position_gains", {}).get("wald_tau")
    # ---- downstream metrics per cell
    sea = tag != "f3-base4p"
    cols = ([("vp_round19", "VP r19", 2, 1), ("turns", "game turns", 1, 1), ("total_pips", "setup pips", 1, 1),
             ("lumber_wool_pips", "L+W pips", 1, 1), ("ore_grain_pips", "O+G pips", 1, 1),
             ("new_island", "foreign island %", 1, 100), ("first_ship_round", "1st ship round*", 1, 1),
             ("ships_built", "ships built", 2, 1), ("gold_received", "gold cards", 2, 1),
             ("longest_road", "LR %", 1, 100), ("largest_army", "LA %", 1, 100)] if sea else
            [("vp_round19", "VP r19", 2, 1), ("turns", "game turns", 1, 1), ("total_pips", "setup pips", 1, 1),
             ("ore_grain_pips", "O+G pips", 1, 1), ("longest_road", "LR %", 1, 100), ("largest_army", "LA %", 1, 100),
             ("setup_port", "setup port %", 1, 100), ("port_trade_used", "used a port %", 1, 100),
             ("settlements_built", "settlements built", 2, 1), ("cities_built", "cities built", 2, 1)])
    L += ["", f"Downstream metrics per cell (means over {seat_games // len(fm):,} seat-games per cell, "
          f"{games:,} games). LR / LA = holder at the end; " + ("foreign island = settled an island other than "
          "its home (+2 VP); *1st ship round = own-round index of the first paid ship, seats that built one. "
          if sea else "setup port = a setup settlement on a port; used a port = at least one 3:1 / 2:1 bank trade. "),
          "", "| cell (S / P) | raw win % | " + " | ".join(c[1] for c in cols) + " |", "|---" * (2 + len(cols)) + "|"]
    for c in cells:
        m = c["metrics"]
        L.append(f"| {c['S']} / {c['P']} | {f(100 * c['raw_win_rate'], 1, False)} | "
                 + " | ".join(f(None if m.get(k) is None else m[k] * sc, d, False) for k, _, d, sc in cols) + " |")
    out["setup_r2"] = fac.get("setup_r2")
    return "\n".join(L) + "\n", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--tags", nargs="*", default=list(STUDIES))
    a = ap.parse_args()
    R = Path(a.results)
    md, js = [], {}
    for tag in a.tags:
        text, data = study_tables(tag, R)
        md.append(text)
        js[tag] = data
    Path(a.out).write_text("\n".join(md))
    Path(a.json).write_text(json.dumps(js, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
