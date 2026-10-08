"""Analysis for the Builder robustness confirmation (docs/benchmarks/builder-robustness-2026-10-08.md).

Reads the framework run directories work/experiments/builder-robustness-* and
the external AlphaBeta rows, applies the registered statistics and promotion
rule, writes docs/benchmarks/builder-robustness-2026-10-08.json and prints the
Markdown tables for the write-up.

Registered statistics (see the document): the unit is a board; a policy's board
win rate is its wins over its seat-games on that board (all rotations together);
truncated and errored games are non-wins and stay in the denominator; intervals
are board-clustered percentile bootstraps (resample boards with replacement,
10000 draws, numpy default_rng(20261008)); the paired difference resamples the
same boards in both arms of a panel.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

TREE = Path(__file__).resolve().parents[1]
EXPERIMENTS = TREE / "work/experiments"
EXTERNAL = TREE / "work/builder-robustness-20261008/external"
EXTERNAL_BOARDS_REGISTERED = 200  # the registered target; fewer boards marks the panel incomplete
TUNED = "catan_engine.builder_params:tuned_fixed"
DEFAULT = "builder"
IDENTITY = "catan_engine.builder_params:default_params"
MCTS = "catan_engine.expansion_mcts:SearchPolicy"
DRAWS = 10000
SEED = 20261008

# panel key -> (players, tuned run, default run, focal policy in the tuned run, focal in the default run, orientation)
# orientation: how the panel's "tuned advantage" statistic is formed (all reported with tuned > default positive).
PANELS = {
    "1: 4p vs MCTS v2": dict(players=4, tuned="builder-robustness-4p-fixed-vs-mcts",
                             default="builder-robustness-4p-default-vs-mcts", tuned_focal=TUNED, default_focal=DEFAULT,
                             advantage="paired"),
    "2: 3p vs MCTS v2": dict(players=3, tuned="builder-robustness-3p-fixed-vs-mcts",
                             default="builder-robustness-3p-default-vs-mcts", tuned_focal=TUNED, default_focal=DEFAULT,
                             advantage="paired"),
    "3: 5p vs Builders": dict(players=5, tuned="builder-robustness-5p-fixed-vs-builder",
                              default="builder-robustness-5p-default-vs-builder", tuned_focal=TUNED,
                              default_focal=IDENTITY, advantage="excess"),
    "3: 6p vs Builders": dict(players=6, tuned="builder-robustness-6p-fixed-vs-builder",
                              default="builder-robustness-6p-default-vs-builder", tuned_focal=TUNED,
                              default_focal=IDENTITY, advantage="excess"),
    # Panels 4(i) and 4(ii) read both arms from one run (the other policy's seats of the same games), so there is
    # no paired difference: the two arms' rates are complementary.
    "4(i): 4p lone default vs 3 tuned": dict(players=4, tuned="builder-robustness-4p-default-vs-fixed",
                                             default="builder-robustness-4p-default-vs-fixed",
                                             tuned_focal=TUNED, default_focal=DEFAULT, advantage="mirror"),
    "4(ii): 4p tuned pair vs default pair": dict(players=4, tuned="builder-robustness-4p-pair",
                                                 default="builder-robustness-4p-pair",
                                                 tuned_focal=TUNED, default_focal=DEFAULT, advantage="pair"),
}
MEDIATORS = ["discarded_cards", "turns_over_limit", "mean_hand_end_turn", "roads_built", "longest_route",
             "vp_longest_road", "held_longest_road", "dev_bought", "knights_played", "vp_largest_army",
             "settlements_built", "cities_built", "start_pips", "start_diversity", "own_turns", "vp"]


def rows_of(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def seat_metrics(box):
    b, inv, vp, cards = box["building"], box["inventory"], box["vp_sources"], box["cards"]
    return {
        "discarded_cards": box["transfers"]["forced_discards"].get("discard", 0),
        "turns_over_limit": inv["turns_ending_over_limit"], "mean_hand_end_turn": inv["mean_hand_at_turn_end"],
        "roads_built": b["counts"].get("road", 0), "longest_route": b["longest_route"],
        "vp_longest_road": vp["longest_road"], "held_longest_road": float(vp["longest_road"] > 0),
        "dev_bought": b["counts"].get("development", 0), "knights_played": cards["knights_played"],
        "vp_largest_army": vp["largest_army"],
        "settlements_built": b["counts"].get("settlement", 0), "cities_built": b["counts"].get("city", 0),
        "start_pips": box["placements"]["pips"], "start_diversity": box["placements"]["diversity"],
        "own_turns": box["outcome"]["own_turns"], "vp": box["outcome"]["vp"],
    }


def load_run(name: str, focal: str):
    """Per-board (seat_games, wins) of ``focal``, integrity counts, seat breakdown and mediators."""
    directory = EXPERIMENTS / name
    if not (directory / "games.jsonl.gz").exists():
        return None
    spec = json.loads((directory / "spec.json").read_text())
    players = spec["rules"]["players"]
    games = defaultdict(lambda: [0, 0])
    by_seat = [[0, 0] for _ in range(players)]
    mediators = defaultdict(list)
    counts = {"completed": 0, "truncated": 0, "error": 0, "box_not_ok": 0}
    seeds = defaultdict(set)  # board_index -> {(board_seed, game seed, dice_index)}: the pairing key across arms
    for row in rows_of(directory):
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
        seeds[row["board_index"]].add((row["board_seed"], row["seed"], row["dice_index"]))
        box = row.get("stats") or {}
        ok = box.get("status") == "ok"
        if row["outcome"] == "completed" and not ok:
            counts["box_not_ok"] += 1
        for seat, name_ in enumerate(row["seats"]):
            if name_ != focal:
                continue
            won = int(row["winner"] == seat)  # truncated/errored: winner is None, a non-win
            games[row["board_index"]][0] += 1
            games[row["board_index"]][1] += won
            by_seat[seat][0] += 1
            by_seat[seat][1] += won
            if ok:
                for k, v in seat_metrics(box["seats"][seat]).items():
                    mediators[k].append(v)
    runs = spec["provenance"].get("runs", [])
    wrote = [r for r in runs if r.get("tasks_run")]
    return {
        "name": name, "dir": str(directory.relative_to(TREE)), "focal": focal, "players": players,
        "seats_per_game": spec["lineup"].count(focal),
        "boards_spec": spec["boards"]["count"], "boards_seed": spec["boards"]["seed"],
        "focal_policy_hash": spec.get("code", {}).get("policies", {}).get(focal, {}).get("policy_hash"),
        "status": "official" if wrote and all(r["status"] == "official" for r in wrote) else "exploratory",
        "commits": sorted({r["git"]["commit"][:12] for r in runs}),
        "games": sum(counts[k] for k in ("completed", "truncated", "error")), "counts": counts,
        "per_board": dict(sorted(games.items())), "seeds": {b: sorted(v) for b, v in seeds.items()},
        "by_seat": [{"seat": s, "seat_games": g, "wins": w, "win_rate": w / g if g else None}
                    for s, (g, w) in enumerate(by_seat)],
        "mediators": {k: float(np.mean(v)) for k, v in mediators.items()},
        "mediator_seat_games": len(mediators["vp"]) if mediators else 0,
    }


def load_external():
    path = EXTERNAL / "rows-alphabeta3.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    seal = json.loads((EXTERNAL / "seal.json").read_text())
    panel = json.loads((EXTERNAL / "panel.json").read_text()) if (EXTERNAL / "panel.json").exists() else {}
    out = {}
    for label in ("fixed", "default"):
        mine = [r for r in rows if r["label"] == label]
        games = defaultdict(lambda: [0, 0])
        by_seat = [[0, 0] for _ in range(3)]
        for r in mine:
            won = int(bool(r["won"]) and r["outcome"] == "completed")
            games[r["board"]][0] += 1
            games[r["board"]][1] += won
            by_seat[r["seat"]][0] += 1
            by_seat[r["seat"]][1] += won
        out[label] = {
            "games": len(mine), "counts": {"completed": sum(r["outcome"] == "completed" for r in mine),
                                           "truncated": sum(r["outcome"] != "completed" for r in mine), "error": 0},
            "per_board": dict(sorted(games.items())), "players": 3,
            "by_seat": [{"seat": s, "seat_games": g, "wins": w, "win_rate": w / g if g else None}
                        for s, (g, w) in enumerate(by_seat)],
            "mediators": {"discarded_cards": float(np.mean([r["discard_cards"] for r in mine])),
                          "mean_hand_end_turn": float(np.mean([r["mean_end_hand"] for r in mine
                                                               if r["mean_end_hand"] is not None])),
                          "own_turns": float(np.mean([r["turns"] for r in mine])) / 3,
                          "vp": float(np.mean([r["scores"][r["seat"]] for r in mine]))},
            "mean_seconds": float(np.mean([r["seconds"] for r in mine])),
        }
    boards = len(out["fixed"]["per_board"])
    return {"rows": out, "seal_commit": seal["git_commit"], "seal_sha256": __import__("hashlib").sha256(
        (EXTERNAL / "seal.json").read_bytes()).hexdigest(), "boards": boards,
            "complete": panel.get("boards") == boards and boards >= EXTERNAL_BOARDS_REGISTERED}


def rates(per_board, boards):
    g = np.array([per_board.get(b, (0, 0))[0] for b in boards], dtype=float)
    w = np.array([per_board.get(b, (0, 0))[1] for b in boards], dtype=float)
    return g, w


def boot(stat, n_boards, seed=SEED):
    """stat(idx) over board indices; percentile 95% interval."""
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n_boards))
    draws = np.array([stat(rng.integers(0, n_boards, n_boards)) for _ in range(DRAWS)])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(point), "ci95": [float(lo), float(hi)]}


def pooled_rate(g, w):
    return lambda idx: float(w[idx].sum() / g[idx].sum())


def analyse_panel(key, cfg, runs):
    players = cfg["players"]
    fair = 1 / players
    tuned = runs.get((cfg["tuned"], cfg["tuned_focal"])) if cfg["tuned"] else None
    default = runs.get((cfg["default"], cfg["default_focal"])) if cfg["default"] else None
    entry = {"players": players, "fair_share": fair, "orientation": cfg["advantage"], "arms": {}}
    arms = {"tuned": tuned, "default": default}
    present = {k: v for k, v in arms.items() if v is not None}
    if not present:
        return None
    boards = sorted(set().union(*[set(v["per_board"]) for v in present.values()]))
    vecs = {}
    for arm, run in present.items():
        g, w = rates(run["per_board"], boards)
        vecs[arm] = (g, w)
        r = boot(pooled_rate(g, w), len(boards))
        k = run["seats_per_game"]  # combined rate of all seats the focal fills (1 unless the policy is repeated)
        entry["arms"][arm] = {
            "run": run["name"], "focal": run["focal"], "status": run["status"], "commits": run["commits"],
            "focal_policy_hash": run["focal_policy_hash"], "boards": int((g > 0).sum()),
            "seat_games": int(g.sum()), "wins": int(w.sum()), "games": run["games"], "counts": run["counts"],
            "seats_per_game": k, "fair_share": k * fair,
            "win_rate": k * r["estimate"], "win_rate_ci95": [k * r["ci95"][0], k * r["ci95"][1]],
            "excess": k * (r["estimate"] - fair), "excess_ci95": [k * (r["ci95"][0] - fair), k * (r["ci95"][1] - fair)],
            "by_seat": run["by_seat"], "mediators": run["mediators"], "mediator_seat_games": run["mediator_seat_games"],
        }
    if tuned is not None and default is not None and cfg["tuned"] != cfg["default"]:
        # Pairing invariant: board i must be the same board and dice seeds in both arms.
        for b in boards:
            if b in tuned["seeds"] and b in default["seeds"] and tuned["seeds"][b] != default["seeds"][b]:
                raise SystemExit(f"{key}: board {b} has different seeds in the tuned and default arms; not paired")
        gt, wt = vecs["tuned"]
        gd, wd = vecs["default"]
        both = (gt > 0) & (gd > 0)
        rt, rd = np.where(both, wt / np.maximum(gt, 1), np.nan), np.where(both, wd / np.maximum(gd, 1), np.nan)
        d = (rt - rd)[both]
        entry["paired"] = {"boards": int(both.sum()), **boot(lambda idx: float(d[idx].mean()), int(both.sum()))}
    adv = cfg["advantage"]
    if adv == "paired":
        if "paired" in entry:
            entry["tuned_advantage"] = {"definition": "tuned minus default board win rate, paired", **entry["paired"]}
    elif adv == "excess":
        a = entry["arms"]["tuned"]
        entry["tuned_advantage"] = {"definition": "tuned win rate minus 1/players (primary); paired vs identity secondary",
                                    "estimate": a["excess"], "ci95": a["excess_ci95"]}
    elif adv == "mirror":
        a = entry["arms"]["default"]
        entry["tuned_advantage"] = {"definition": "1/players minus the lone default's win rate",
                                    "estimate": fair - a["win_rate"],
                                    "ci95": [fair - a["win_rate_ci95"][1], fair - a["win_rate_ci95"][0]]}
    elif adv == "pair":
        a = entry["arms"]["tuned"]  # win_rate here is the pair's combined rate (2 seats of 4)
        entry["tuned_advantage"] = {"definition": "tuned pair's combined win rate minus 1/2",
                                    "estimate": a["win_rate"] - 0.5,
                                    "ci95": [a["win_rate_ci95"][0] - 0.5, a["win_rate_ci95"][1] - 0.5]}
    return entry


def analyse_external(ext):
    if ext is None:
        return None
    boards = sorted(ext["rows"]["fixed"]["per_board"])
    entry = {"players": 3, "fair_share": 1 / 3, "orientation": "paired", "boards": len(boards),
             "complete": ext["complete"], "registered_boards": EXTERNAL_BOARDS_REGISTERED,
             "seal_commit": ext["seal_commit"], "seal_sha256": ext["seal_sha256"], "arms": {}}
    vecs = {}
    for arm, label in (("tuned", "fixed"), ("default", "default")):
        run = ext["rows"][label]
        g, w = rates(run["per_board"], boards)
        vecs[arm] = (g, w)
        r = boot(pooled_rate(g, w), len(boards))
        entry["arms"][arm] = {"focal": label, "seat_games": int(g.sum()), "wins": int(w.sum()), "games": run["games"],
                              "counts": run["counts"], "seats_per_game": 1, "fair_share": 1 / 3,
                              "win_rate": r["estimate"], "win_rate_ci95": r["ci95"],
                              "excess": r["estimate"] - 1 / 3, "excess_ci95": [r["ci95"][0] - 1 / 3, r["ci95"][1] - 1 / 3],
                              "by_seat": run["by_seat"], "mediators": run["mediators"], "mean_seconds": run["mean_seconds"]}
    gt, wt = vecs["tuned"]
    gd, wd = vecs["default"]
    d = wt / gt - wd / gd
    entry["paired"] = {"boards": len(boards), **boot(lambda idx: float(d[idx].mean()), len(boards))}
    entry["tuned_advantage"] = {"definition": "tuned minus default board win rate, paired", **entry["paired"]}
    return entry


def verdict(panels, external_unavailable=False):
    """The registered promotion rule, applied literally.

    The rule needs every registered panel. A missing or incomplete panel leaves the verdict
    pending, except the external panel when it is declared unavailable (the registration
    allows the rule to be evaluated on the remaining panels only in that case).
    """
    mcts = ["1: 4p vs MCTS v2", "2: 3p vs MCTS v2"]
    checks = {}
    for key in mcts:
        p = panels.get(key)
        ok = p is not None and "paired" in p and p["paired"]["estimate"] > 0 and p["paired"]["ci95"][0] > 0
        checks[key] = {"required": "paired difference > 0 with CI excluding 0", "passed": bool(ok),
                       "estimate": None if p is None or "paired" not in p else p["paired"]["estimate"],
                       "ci95": None if p is None or "paired" not in p else p["paired"]["ci95"]}
    negatives, missing, incomplete = [], [], []
    for key, p in panels.items():
        if p is None or "tuned_advantage" not in p:
            missing.append(key)
            continue
        if p.get("complete") is False:
            incomplete.append(key)
        if key not in mcts and p["tuned_advantage"]["ci95"][1] < 0:
            negatives.append(key)
    external = "5: external AlphaBeta 3p"
    blocking = [k for k in missing + incomplete if not (k == external and external_unavailable)]
    primary = all(c["passed"] for c in checks.values())
    if blocking:
        recommend = None
        reason = f"pending: panels not finished: {blocking}"
    elif not primary:
        recommend, reason = False, "a primary MCTS check failed"
    elif negatives:
        recommend, reason = False, f"significantly negative panel(s): {negatives}"
    else:
        recommend, reason = True, "both primary checks passed and no panel is significantly negative"
    return {"primary_checks": checks, "significantly_negative_panels": negatives, "panels_missing": missing,
            "panels_incomplete": incomplete, "external_declared_unavailable": external_unavailable,
            "recommend_promotion": recommend, "reason": reason}


def pct(x):
    return f"{100 * x:+.1f}" if x is not None else "n/a"


def fmt_ci(e):
    return f"{pct(e['estimate'])} [{pct(e['ci95'][0])}, {pct(e['ci95'][1])}]"


def markdown(result):
    out = ["### Headline per panel", "",
           "| Panel | Games (tuned / default) | Tuned win rate [95%] | Default win rate [95%] | Fair share | Tuned advantage [95%] | Paired diff [95%] |",
           "|---|---|---|---|---|---|---|"]
    for key, p in result["panels"].items():
        if p is None:
            out.append(f"| {key} | not run | | | | | |")
            continue
        if p.get("complete") is False:
            key = f"{key} (INCOMPLETE: {p['boards']}/{p['registered_boards']} boards)"
        t, d = p["arms"].get("tuned"), p["arms"].get("default")
        cell = lambda a: "-" if a is None else f"{100 * a['win_rate']:.1f}% [{100 * a['win_rate_ci95'][0]:.1f}, {100 * a['win_rate_ci95'][1]:.1f}]"  # noqa: E731
        games = " / ".join(str(a["games"]) if a else "-" for a in (t, d))
        paired = fmt_ci(p["paired"]) if "paired" in p else "-"
        advantage = fmt_ci(p["tuned_advantage"]) if "tuned_advantage" in p else "pending"
        fair = " / ".join(f"{100 * a['fair_share']:.1f}%" for a in (t, d) if a) if (t and d and t["fair_share"] != d["fair_share"]) else f"{100 * (t or d)['fair_share']:.1f}%"
        out.append(f"| {key} | {games} | {cell(t)} | {cell(d)} | {fair} | "
                   f"{advantage} | {paired} |")
    out += ["", "### Integrity", "", "| Panel | Arm | Run | Status | Completed | Truncated | Errored | Box not ok |",
            "|---|---|---|---|---|---|---|---|"]
    for key, p in result["panels"].items():
        if p is None:
            continue
        for arm, a in p["arms"].items():
            c = a["counts"]
            out.append(f"| {key} | {arm} | `{a.get('run', a['focal'])}` | {a.get('status', 'external')} | "
                       f"{c.get('completed', 0)} | {c.get('truncated', 0)} | {c.get('error', 0)} | {c.get('box_not_ok', 0)} |")
    out += ["", "### Seat position (focal win rate by seat)", "", "| Panel | Arm | " +
            " | ".join(f"seat {s}" for s in range(6)) + " |", "|---|---|" + "---|" * 6]
    for key, p in result["panels"].items():
        if p is None:
            continue
        for arm, a in p["arms"].items():
            cells = [f"{100 * s['win_rate']:.1f}% ({s['seat_games']})" if s["win_rate"] is not None else "" for s in a["by_seat"]]
            cells += [""] * (6 - len(cells))
            out.append(f"| {key} | {arm} | " + " | ".join(cells) + " |")
    out += ["", "### Behaviour mediators (means per focal seat-game, box scores)", "",
            "| Panel | Arm | n | discards | turns >7 | hand | roads | LR VP | LR held | dev | knights | settl. | cities | setup pips | own turns | VP |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, p in result["panels"].items():
        if p is None:
            continue
        for arm, a in p["arms"].items():
            m = a["mediators"]
            f = lambda k, d=2: f"{m[k]:.{d}f}" if k in m else "" # noqa: E731
            out.append(f"| {key} | {arm} | {a.get('mediator_seat_games', a['games'])} | {f('discarded_cards')} | {f('turns_over_limit')} | "
                       f"{f('mean_hand_end_turn')} | {f('roads_built')} | {f('vp_longest_road')} | {f('held_longest_road')} | "
                       f"{f('dev_bought')} | {f('knights_played')} | {f('settlements_built')} | {f('cities_built')} | "
                       f"{f('start_pips', 1)} | {f('own_turns', 1)} | {f('vp')} |")
    v = result["verdict"]
    out += ["", "### Promotion rule", ""]
    for key, c in v["primary_checks"].items():
        out.append(f"- {key}: paired tuned minus default {fmt_ci(c) if c['estimate'] is not None else 'missing'} -> "
                   f"{'passed' if c['passed'] else 'NOT passed'}")
    out.append(f"- Panels with a tuned-advantage interval entirely below 0: {v['significantly_negative_panels'] or 'none'}")
    if v["panels_missing"]:
        out.append(f"- Panels not run: {v['panels_missing']}")
    if v["panels_incomplete"]:
        out.append(f"- Panels incomplete (fewer boards than registered): {v['panels_incomplete']}")
    word = {True: "yes", False: "no", None: "pending"}[v["recommend_promotion"]]
    out.append(f"- **Recommend promotion: {word}** ({v['reason']})")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TREE / "docs/benchmarks/builder-robustness-2026-10-08.json")
    parser.add_argument("--external-unavailable", action="store_true",
                        help="the pinned adapter could not run: evaluate the rule on the framework panels only")
    args = parser.parse_args()
    runs = {}
    for cfg in PANELS.values():
        for arm, focal in (("tuned", cfg["tuned_focal"]), ("default", cfg["default_focal"])):
            name = cfg[arm]
            if name and (name, focal) not in runs:
                r = load_run(name, focal)
                if r is not None:
                    runs[(name, focal)] = r
    panels = {key: analyse_panel(key, cfg, runs) for key, cfg in PANELS.items()}
    panels["5: external AlphaBeta 3p"] = analyse_external(load_external())
    result = {"study": "builder-robustness-2026-10-08", "bootstrap": {"draws": DRAWS, "seed": SEED},
              "panels": panels, "verdict": verdict(panels, args.external_unavailable)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(markdown(result))


if __name__ == "__main__":
    main()
