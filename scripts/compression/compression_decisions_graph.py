#!/usr/bin/env python3
"""State-compression milestone G2: decisions of the G1 graph value model on the decision banks.

The G1 graph model (``compression_graph.score_views``, mean over ``g1/models/graph-s*.pt``) scores
every OFFERED candidate of every bank position, in the two M2b arms:

- ``as_is``: the mover's view right after the action;
- ``projected``: the same afterstate after the mover then ends its turn (the mover's view at the
  next seat's turn start); end_turn, game-over candidates and those after which end_turn is not
  legal keep their afterstate.

The bank stores token/flat arrays, not views, so afterstates are re-derived from the bank's replay
exactly as ``compression_decisions.project_position`` does (same envs, same determinization seeds
for buy_development, mean over the stored draws with the stored weights); every re-derived
afterstate is checked against the stored flat/Builder-56 arrays, and every projected one against
``project_position``'s projected arrays. Pick = argmax, first index on ties (canonical order);
the tie-averaged Δwin breaks ties within ``--tol`` uniformly in expectation.

The M2b models ``pls_d2_56`` and ``attn_full`` are re-scored with ``compression_decisions``'s
loaders on ``--m2b/models`` (their M2b numbers are reproduced as a check) and compared PAIRED with
the graph model on the same positions (per-position value difference of the picks, bootstrap CI).

    python scripts/compression_decisions_graph.py --bank ../bank/base-p100-n64 --bank ../bank/smoke-n16 \
        --m2b ../m2b-full --out ../g2
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_decisions as cd  # noqa: E402

from catan_engine import decision_bank as db  # noqa: E402

ARMS = cd.ARMS
OTHERS = ("pls_d2_56", "attn_full")
TOL = 1e-6


# ====================================================================== afterstate views

def afterstate_views(position: dict, replay: dict) -> tuple[list[dict], Counter]:
    """Per stored afterstate row of an OFFERED candidate: its as_is and projected mover views.

    Mirrors ``cd.project_position``: same env, same determinization seeds, same projection rules.
    Returns entries {row, candidate, as_is, projected, projected_flat, projected_b56} (the token-encoder
    flat / Builder-56 of the projected env; flat is cross-checked against ``project_position``).
    """
    meta, arrays = position["meta"], position["arrays"]
    env = db.env_at(replay, meta["step"])
    mover = meta["mover"]
    if env.actor != mover or not db.own_main_decision(env):
        raise AssertionError(f"{meta['position_id']}: replay is not at the mover's decision")
    layout = db.st.Layout.from_view(env.observe(mover)["view"])
    position_seed = db.seed_of("position", meta["position_id"])
    out, counts = [], Counter()
    for c, action in enumerate(meta["candidates"]):
        if not meta["choice"][c]:
            continue
        rows = np.flatnonzero(arrays["after_candidate"] == c)
        if action["type"] == "buy_development":
            envs = []
            for m in range(meta["draws"]):
                e = db.determinize(env, mover, db.seed_of("draw", position_seed, m))
                e.step(mover, dict(action))
                envs.append(e)
        else:
            e = db.fork_env(env)
            e.step(mover, dict(action))
            envs = [e]
        if len(envs) != len(rows):
            raise AssertionError(f"{meta['position_id']} candidate {c}: {len(envs)} afterstates, {len(rows)} stored")
        for r, e in zip(rows, envs):
            again = db.encode_mover(e, mover, layout)
            if not (np.array_equal(again["flat"], arrays["after_flat"][r])
                    and np.array_equal(again["b56"], arrays["after_b56"][r])):
                raise AssertionError(f"{meta['position_id']} candidate {c}: re-derived afterstate differs from the bank")
            as_is = copy.deepcopy(e.observe(mover)["view"])
            entry = {"row": int(r), "candidate": c, "as_is": as_is, "projected": as_is,
                     "projected_flat": again["flat"], "projected_b56": again["b56"]}
            if action["type"] == "end_turn":
                counts["end_turn (already a turn start)"] += 1
            elif e.actor is None:
                counts["game over (kept)"] += 1
            elif not (e.actor == mover and any(a["type"] == "end_turn" for a in e.observe(mover)["action_templates"])):
                counts["end_turn not legal (kept)"] += 1
            else:
                e.step(mover, {"type": "end_turn"})
                entry["projected"] = copy.deepcopy(e.observe(mover)["view"])
                projected = db.encode_mover(e, mover, layout)
                entry["projected_flat"], entry["projected_b56"] = projected["flat"], projected["b56"]
                counts["projected"] += 1
            out.append(entry)
    return out, counts


def graph_scores(position: dict, entries: list[dict], score) -> dict[str, np.ndarray]:
    """Per arm: weighted mean graph score per candidate (extras -inf), as ``db.score_candidates``."""
    mover = position["meta"]["mover"]
    weight = position["arrays"]["after_weight"].astype(np.float64)
    n_cand = len(position["meta"]["candidates"])
    views = [e["as_is"] for e in entries] + [e["projected"] for e in entries]
    p = score(views, mover)
    out = {}
    for k, arm in enumerate(ARMS):
        s = np.zeros(n_cand)
        s[~np.asarray(position["meta"]["choice"])] = -np.inf
        for e, v in zip(entries, p[k * len(entries):(k + 1) * len(entries)]):
            s[e["candidate"]] += weight[e["row"]] * float(v)
        out[arm] = s
    return out


# ====================================================================== evaluation

def tied_set(scores: np.ndarray, tol: float) -> np.ndarray:
    return np.flatnonzero(scores >= scores.max() - tol)


def tie_values(bank: list[dict], scores: list[np.ndarray], tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Per position: expected win value / margin of a uniform pick among the tied maxima."""
    win, margin = [], []
    for p, s in zip(bank, scores):
        tied = tied_set(s, tol)
        win.append(db.candidate_values(p)[tied].mean())
        margin.append(p["arrays"]["margin"].astype(np.float64).mean(1)[tied].mean())
    return np.asarray(win), np.asarray(margin)


def road_behaviour(bank: list[dict], scores: list[np.ndarray], picks: list[int], tol: float) -> dict:
    """How the model separates road candidates, and whether its road matches Builder's road."""
    multi = distinct = road_tied_max = 0
    both_road = same_road = 0
    for p, s, c in zip(bank, scores, picks):
        cands, choice = p["meta"]["candidates"], p["meta"]["choice"]
        roads = [i for i, a in enumerate(cands) if a["type"] == "build_route" and choice[i]]
        if len(roads) >= 2:
            multi += 1
            rs = np.sort(s[roads])
            distinct += int(np.all(np.diff(rs) > tol))
            tied = tied_set(s, tol)
            road_tied_max += int(sum(1 for i in tied if i in roads) > 1)
        b = p["meta"]["builder_index"]
        if cands[b]["type"] == "build_route" and cands[c]["type"] == "build_route":
            both_road += 1
            same_road += int(c == b)
    return {"positions_with_2plus_roads": multi, "all_road_scores_distinct": distinct,
            "several_roads_tied_at_max": road_tied_max,
            "both_picked_road": both_road, "same_road_as_builder": same_road}


def paired(bank: list[dict], a: list[int], b: list[int], ta: np.ndarray, tb: np.ndarray, rounds: int) -> dict:
    v = [db.candidate_values(p) for p in bank]
    d = np.asarray([vi[i] - vi[j] for vi, i, j in zip(v, a, b)])
    dt = ta - tb
    return {"diff": float(d.mean()), "ci95": db._bootstrap_ci(d, rounds, 0),
            "tie_avg_diff": float(dt.mean()), "tie_avg_ci95": db._bootstrap_ci(dt, rounds, 0),
            "agree": float(np.mean([i == j for i, j in zip(a, b)]))}


def evaluate(bank: list[dict], scores: dict[str, list[np.ndarray]], *, tol: float, rounds: int,
             m2b_ref: dict | None) -> dict:
    """``scores[key]`` per position for keys graph|arm and <other>|arm."""
    picks = {"builder": [p["meta"]["builder_index"] for p in bank]}
    tie_win, extra = {}, {}
    for key, s in scores.items():
        tol_key = tol if key.startswith("graph|") else 1e-9  # M2b used 1e-9 for its models
        chosen = [int(np.argmax(x)) for x in s]
        picks[key] = chosen
        win, margin = tie_values(bank, s, tol_key)
        builder_v = np.asarray([db.candidate_values(p)[p["meta"]["builder_index"]] for p in bank])
        builder_m = np.asarray([p["arrays"]["margin"].astype(np.float64).mean(1)[p["meta"]["builder_index"]]
                                for p in bank])
        tie_win[key] = win
        extra[key] = {"tie_avg_win_diff": float((win - builder_v).mean()),
                      "tie_avg_ci95": db._bootstrap_ci(win - builder_v, rounds, 0),
                      "tie_avg_margin_diff": float((margin - builder_m).mean()),
                      "tie_tolerance": tol_key,
                      "ties": sum(int(len(tied_set(x, tol_key)) > 1) for x in s),
                      "ties_at_1e-9": sum(int(len(tied_set(x, 1e-9)) > 1) for x in s),
                      "end_turn_rate": float(np.mean([cd.candidate_type(p, c) == "end_turn" for p, c in zip(bank, chosen)])),
                      "by_type": cd.by_type(bank, chosen),
                      "pick_types": dict(Counter(cd.candidate_type(p, c) for p, c in zip(bank, chosen))),
                      "roads": road_behaviour(bank, s, chosen, tol_key)}
    always_end = []
    for p in bank:
        offered = [c for c, (a, ok) in enumerate(zip(p["meta"]["candidates"], p["meta"]["choice"]))
                   if ok and a["type"] == "end_turn"]
        always_end.append(offered[0] if offered else next(c for c, ok in enumerate(p["meta"]["choice"]) if ok))
    picks["always_end_turn"] = always_end
    extra["always_end_turn"] = {"end_turn_rate": float(np.mean([cd.candidate_type(p, c) == "end_turn"
                                                                 for p, c in zip(bank, always_end)])),
                                "ties": 0, "by_type": cd.by_type(bank, always_end)}
    report = db.evaluate_picks(bank, picks, rounds=rounds, seed=0)
    for key, value in extra.items():
        report[key].update(value)
    report["builder"].update({"end_turn_rate": float(np.mean([cd.candidate_type(p, p["meta"]["builder_index"]) == "end_turn"
                                                              for p in bank])),
                              "ties": 0, "by_type": cd.by_type(bank, picks["builder"]),
                              "pick_types": dict(Counter(cd.candidate_type(p, p["meta"]["builder_index"]) for p in bank))})
    pairs = {}
    for g in ARMS:
        for other in OTHERS:
            for arm in ARMS:
                a, b = f"graph|{g}", f"{other}|{arm}"
                pairs[f"{a} - {b}"] = paired(bank, picks[a], picks[b], tie_win[a], tie_win[b], rounds)
    check = {}
    if m2b_ref is not None:
        for other in OTHERS:
            for arm in ARMS:
                key = f"{other}|{arm}"
                ref = m2b_ref[key]
                check[key] = {"win_diff": [report[key]["win_diff_vs_builder"], ref["win_diff_vs_builder"]],
                              "tie_avg": [report[key]["tie_avg_win_diff"], ref["tie_avg_win_diff"]],
                              "ties": [report[key]["ties"], ref["ties"]]}
                check[key]["match"] = (abs(check[key]["win_diff"][0] - check[key]["win_diff"][1]) < 1e-12
                                       and abs(check[key]["tie_avg"][0] - check[key]["tie_avg"][1]) < 1e-12
                                       and check[key]["ties"][0] == check[key]["ties"][1])
    return {"results": report, "paired": pairs, "m2b_reproduction": check,
            "random_expected": cd.random_expected(bank), "picks": picks}


# ====================================================================== sanity checks

def sanity(bank: list[dict], replays: dict, entries: list[list[dict]], scores: list[dict], score) -> dict:
    """(1) end_turn's afterstate score = score_views on the next turn-start view from the replay itself
    (positions where Builder ended its turn: the replay continues with end_turn); (2) road afterstates
    differ: two different road candidates' scores in every position with >= 2 offered roads."""
    end_checks, end_max_abs = 0, 0.0
    road_pairs = road_equal = 0
    for p, ent, s in zip(bank, entries, scores):
        meta = p["meta"]
        cands = meta["candidates"]
        b = meta["builder_index"]
        if cands[b]["type"] == "end_turn" and meta["choice"][b]:
            env = db.env_at(replays[meta["game_index"]], meta["step"] + 1)
            direct = float(score([env.observe(meta["mover"])["view"]], meta["mover"])[0])
            end_max_abs = max(end_max_abs, abs(direct - s["as_is"][b]), abs(direct - s["projected"][b]))
            end_checks += 1
        roads = [i for i, a in enumerate(cands) if a["type"] == "build_route" and meta["choice"][i]]
        for i in range(len(roads)):
            for j in range(i + 1, len(roads)):
                road_pairs += 1
                road_equal += int(s["as_is"][roads[i]] == s["as_is"][roads[j]])
    return {"end_turn_replay_checks": end_checks, "end_turn_max_abs_diff": end_max_abs,
            "road_pairs": road_pairs, "road_pairs_exactly_equal_as_is": road_equal}


# ====================================================================== report

def _ci(x, ci):
    if ci is None:
        return cd._f(x)
    return f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def bank_lines(label: str, info: dict, res: dict, m2b: str) -> list[str]:
    r = res["results"]
    keys = ["builder"] + [f"graph|{a}" for a in ARMS] + [f"{o}|{a}" for o in OTHERS for a in ARMS] + ["always_end_turn"]
    header = ["model", "arm", "Δwin vs Builder [95% CI]", "Δmargin", "tie-avg Δwin [95% CI]", "oracle regret",
              "top-1 oracle", "agree Builder", "end_turn picks", "tied max (tol)"]
    rows = []
    for key in keys:
        x = r[key]
        name, _, arm = key.partition("|")
        tie = "—" if "tie_avg_win_diff" not in x else _ci(x["tie_avg_win_diff"], x["tie_avg_ci95"])
        ties = str(x["ties"]) + (f" ({x['tie_tolerance']:g})" if "tie_tolerance" in x else "")
        rows.append([name, arm or "—", _ci(x["win_diff_vs_builder"], x["ci95"]), cd._f(x["margin_diff_vs_builder"], 2),
                     tie, cd._f(x["oracle_regret"], 3, False), cd._f(x["agree_oracle"], 2, False),
                     cd._f(x["agree_builder"], 2, False), cd._f(x["end_turn_rate"], 2, False), ties])
    rnd = res["random_expected"]
    rows.append(["random (expected)", "—", cd._f(rnd["win_diff_vs_builder"]), cd._f(rnd["margin_diff_vs_builder"], 2),
                 "—", "—", "—", "—", "—", "—"])
    trows = []
    for key in keys:
        bt = r[key]["by_type"]
        name, _, arm = key.partition("|")
        trows.append([name, arm or "—"] + [f"{bt[t]['n']}: {bt[t]['win_diff']:+.3f} / {bt[t]['regret']:.3f}"
                                           if t in bt else "—" for t in cd.TYPES + ("other",)])
    prows = []
    for k, v in res["paired"].items():
        prows.append([k, _ci(v["diff"], v["ci95"]), _ci(v["tie_avg_diff"], v["tie_avg_ci95"]), cd._f(v["agree"], 2, False)])
    rrows = []
    for key in keys[1:-1]:
        rb = r[key]["roads"]
        rrows.append([key, rb["positions_with_2plus_roads"], rb["all_road_scores_distinct"],
                      rb["several_roads_tied_at_max"], f"{rb['same_road_as_builder']}/{rb['both_picked_road']}",
                      r[key]["ties_at_1e-9"]])
    san = info["sanity"]
    lines = [f"## {label}", "",
             f"`{info['directory']}`: **{info['positions']} positions** "
             f"({'complete bank' if info['complete'] else 'PARTIAL'}), "
             f"{', '.join(map(str, info['continuations']))} paired continuations per candidate. "
             f"Projection: {dict(info['projection'])}.", "",
             cb._table(rows, header), "",
             "### Paired: graph minus M2b model, same positions (per-position value of the picks; 95% bootstrap CI)", "",
             cb._table(prows, ["pair", "Δwin (first-index picks)", "Δwin (tie-averaged)", "same pick"]), "",
             "### Road candidates", "",
             cb._table(rrows, ["model|arm", "positions with ≥2 offered roads", "all road scores distinct",
                               "≥2 roads tied at the max", "same road as Builder / both picked a road",
                               "tied max at 1e-9"]), "",
             "### Picks by candidate type (n picks: mean Δwin vs Builder / mean oracle regret)", "",
             cb._table(trows, ["model", "arm"] + list(cd.TYPES) + ["other (Builder extra)"]), "",
             "### Checks", "",
             f"- Re-derived afterstates matched the stored flat/Builder-56 arrays for every offered row; every "
             f"projected afterstate's token flat matched `project_position`'s ({info['projected_rows_checked']} rows).",
             f"- end_turn afterstate score vs `score_views` on the replay's own next turn-start view (positions where "
             f"Builder ended its turn): {san['end_turn_replay_checks']} positions, max |diff| "
             f"{san['end_turn_max_abs_diff']:.2e}.",
             f"- Road afterstates: {san['road_pairs']} pairs of offered roads, {san['road_pairs_exactly_equal_as_is']} "
             "with exactly equal as_is scores.",
             f"- M2b reproduction (re-scored pls_d2_56 / attn_full vs {m2b}/report.json): "
             + (", ".join(f"{k} {'ok' if v['match'] else 'MISMATCH ' + str(v)}" for k, v in res["m2b_reproduction"].items())
                or "no reference for this bank") + ".", ""]
    return lines


def write_report(out: Path, banks: list[dict], command: str, rounds: int, tol: float, rss_mb: float, m2b: Path) -> None:
    lines = ["# State compression G2: decisions of the graph value model (base bbb)", "",
             "**Development data, exploratory.** The G1 graph model (2 seeds, probabilities averaged; trained on A38 "
             "seqval-bbb turn-start rows) scores the decision-bank candidates exactly as M2b's models did "
             f"(`{m2b}/REPORT.md`): offered candidates only, buy_development = weighted mean over the stored "
             "determinized draws (same seeds), argmax with first-index ties in canonical order (roads < build_city < "
             "build_settlement < buy_development < end_turn); `Δwin` = paired win difference vs Builder's own pick, "
             f"95% bootstrap CI over positions ({rounds} resamples).",
             f"- `tie-avg Δwin` breaks ties among candidates within {tol:g} of the max uniformly (in expectation) for the "
             "graph model; the M2b models keep M2b's 1e-9 so their rows reproduce M2b exactly.",
             "- Arms: `as_is` = mover's view right after the action (mid-turn, phase `action`); `projected` = after "
             "the mover then ends its turn (next seat's turn start, as in training).",
             f"- `pls_d2_56` and `attn_full` rows are re-scored here from `{m2b}/models` and match M2b's report "
             "(see Checks).", ""]
    for b in banks:
        lines += bank_lines(b["label"], b["info"], b["result"], str(m2b))
    lines += ["## Caveats", "",
              "- **Out of distribution.** All models were trained on turn-start rows; as_is candidates are mid-turn "
              "afterstates (end_turn is the only in-distribution one). The projected arm removes the phase/current "
              "player mismatch but still values the position before the next seats act.",
              "- Labels are Builder self-play values with Builder continuations; comparing against Builder's own pick "
              "favours Builder-like choices.",
              "- Positions come two per game, so the position bootstrap CIs are somewhat optimistic; candidate values "
              "are means of 64 (smoke: 16) continuations, so oracle quantities are noisy and biased upward.",
              "- Base game, 3 players, no domestic trade, roads capped at 6 per position; development data, already "
              "examined in M2b; nothing here is confirmatory.",
              f"- Peak RSS of this run: {rss_mb:.0f} MB.", "",
              "## Rerun", "", "```", command, "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bank", type=Path, action="append", required=True)
    parser.add_argument("--m2b", type=Path, required=True, help="M2b output (models/, report.json)")
    parser.add_argument("--graph-models", type=Path, default=None, help="directory of graph-s*.pt (default ../g1/models)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--rounds", type=int, default=2000)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log = cd.Logger(args.out / "run.log")
    command = ("python scripts/compression_decisions_graph.py " + " ".join(f"--bank {b}" for b in args.bank)
               + f" --m2b {args.m2b} --out {args.out}" + (f" --tol {args.tol:g}" if args.tol != TOL else "")
               + (f" --graph-models {args.graph_models}" if args.graph_models else "")
               + (f" --rounds {args.rounds}" if args.rounds != 2000 else ""))
    import compression_graph as cg
    torch = cd._torch()
    torch.set_num_threads(3)

    def score(views, seat):
        return cg.score_views(views, seat, args.graph_models)

    models_dir = args.m2b / "models"
    manifest = json.loads((models_dir / "manifest.json").read_text())
    others = {k: v for k, v in cd.load_models(models_dir, manifest).items() if k in OTHERS}
    m2b_report = json.loads((args.m2b / "report.json").read_text())
    m2b_banks = {Path(b["info"]["directory"]).name: b["result"]["results"] for b in m2b_report["banks"]}
    banks = []
    for directory in args.bank:
        bank, info = cd.load_bank(directory)
        if not bank:
            log(f"{directory}: no finished positions, skipped")
            continue
        t0 = time.time()
        projection, checked = Counter(), 0
        all_entries, gscores, projected = [], [], []
        for p in bank:
            replay = info["replays"][p["meta"]["game_index"]]
            entries, counts = afterstate_views(p, replay)
            q, counts_m2b = cd.project_position(p, replay)
            if counts != counts_m2b:
                raise AssertionError(f"{p['meta']['position_id']}: projection counts differ {counts} vs {counts_m2b}")
            for e in entries:
                if not np.array_equal(e["projected_flat"], q["arrays"]["after_flat"][e["row"]]):
                    raise AssertionError(f"{p['meta']['position_id']} row {e['row']}: projected view differs from M2b")
                checked += 1
            projection.update(counts)
            projected.append(q)
            gscores.append(graph_scores(p, entries, score))
            for e in entries:  # views are only needed for scoring and the end_turn check (recomputed)
                e.pop("as_is"), e.pop("projected"), e.pop("projected_flat"), e.pop("projected_b56")
            all_entries.append(entries)
        log(f"{directory}: {len(bank)} positions scored by the graph model in {time.time() - t0:.0f}s; {dict(projection)}")
        scores = {f"graph|{a}": [s[a] for s in gscores] for a in ARMS}
        for name, model in others.items():
            for arm, positions in (("as_is", bank), ("projected", projected)):
                scores[f"{name}|{arm}"] = cd.model_scores(positions, model)
        ref = m2b_banks.get(directory.name)
        result = evaluate(bank, scores, tol=args.tol, rounds=args.rounds, m2b_ref=ref)
        result["scores"] = {k: [[float(y) if np.isfinite(y) else None for y in x] for x in v]  # extras (-inf) -> null
                            for k, v in scores.items()}
        info["sanity"] = sanity(bank, info["replays"], all_entries, gscores, score)
        info["projection"] = dict(projection)
        info["projected_rows_checked"] = checked
        info.pop("replays")
        log(f"{directory}: sanity {info['sanity']}; m2b reproduction "
            f"{ {k: v['match'] for k, v in result['m2b_reproduction'].items()} }")
        for k in [f"graph|{a}" for a in ARMS]:
            x = result["results"][k]
            log(f"  {k}: Δwin {x['win_diff_vs_builder']:+.4f} {x['ci95']} tie-avg {x['tie_avg_win_diff']:+.4f} ties {x['ties']}")
        banks.append({"label": directory.name, "info": info, "result": result})
    if not banks:
        raise SystemExit("no positions in any bank")
    rss_mb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 0) / 1024
    (args.out / "report.json").write_text(json.dumps(
        {"command": command, "tol": args.tol, "peak_rss_mb": rss_mb,
         "banks": [{"label": b["label"], "info": b["info"], "result": b["result"]} for b in banks]},
        indent=1, allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    write_report(args.out, banks, command, args.rounds, args.tol, rss_mb, args.m2b)
    log(f"wrote {args.out / 'REPORT.md'} (peak RSS {rss_mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
