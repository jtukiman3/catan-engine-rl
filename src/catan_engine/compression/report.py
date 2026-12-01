"""Report: ``COMPRESSION.md`` (plain language first, tables after) and ``compression.json`` (no NaN)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .interpret import STAGES, TOP_K

FEATURE_SET_TITLES = {
    "b56": "Builder-56 (the Builder's hand-made features, Base only)",
    "pooled": "Pooled fields (slot-free: building fields summed per owner, hex fields summed over hexes)",
    "flat": "Raw flat fields (every slot of state_tokens' flat vector)",
}


def jsonable(value: Any) -> Any:
    """Plain JSON: numpy scalars/arrays converted, NaN/inf -> None, private keys (``_*``) dropped."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(jsonable(value), indent=1, allow_nan=False) + "\n")


def pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def ci(d: dict | None, digits: int = 4) -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


# ---------------------------------------------------------------------- plain language

def summary_lines(fs: dict) -> list[str]:
    """The plain-language bullets for one feature set."""
    m = fs["models"]
    full, const = m["full"]["test"], m["constant"]["test"]
    lines = [f"- The full model (all {fs['fields']} varying fields) cuts win-prediction log loss from "
             f"{const:.3f} (knowing nothing) to {full:.3f}"
             + (f"; own VP alone gets {pct(m['own_vp']['recovery'])} of that gain." if "own_vp" in m else ".")]
    curve = {c["k"]: c for c in fs["curve"]["k"]}
    stab = fs["stability"]
    k = stab["k"]
    if k in curve:
        share = {c["field"]: c["share"] for c in stab["claims"]}
        top = ", ".join(f"{c['label']}{'' if share.get(c['field'], 0) >= stab['threshold'] else '*'}"
                        for c in fs["curve"]["k"][:k])
        lines.append(f"- The {k} most informative fields recover {pct(curve[k]['recovery'])} of the full model's gain: "
                     f"{top} (in selection order; * = unstable, see below).")
    points = [f"k={c['k']}: {pct(c['recovery'])}" for c in fs["curve"]["k"] if c["k"] in (1, 2, 4, 8, 16)]
    pls = [f"d={p['d']}: {pct(p['recovery'])}" for p in fs["curve"]["pls"]]
    lines.append(f"- Information curve (share of the full model's gain on test): fields {', '.join(points)}; "
                 f"PLS components {', '.join(pls)}.")
    comps = fs.get("pls_components", [])
    if comps:
        two = next((p for p in fs["curve"]["pls"] if p["d"] == 2), None)
        named = "; ".join(f"component {c['component']} = {c['name']}" for c in comps[:2])
        lines.append(f"- Two PLS components recover {pct(two and two['recovery'])}: {named} "
                     "(+ = raises the win chance).")
    if fs["groups"]:
        parts = []
        for g in fs["groups"]:
            flag = "" if g["stable"] else " (not reliably > 0)"
            parts.append(f"{g['group']} {pct(g['unique'])} / {pct(g['alone'])}{flag}")
        lines.append("- By group (share of the full model's gain lost when the group is removed / recovered by the "
                     "group alone): " + "; ".join(parts) + ".")
    stable = [c for c in stab["claims"] if c["share"] >= stab["threshold"]]
    unstable = [c for c in stab["claims"] if c["share"] < stab["threshold"]]
    lines.append(f"- Stable claims (in the top {k} in >= {pct(stab['threshold'])} of {stab['resamples']} bootstrap "
                 "refits): " + (", ".join(f"{c['label']} ({pct(c['share'])})" for c in stable) or "none") + ".")
    if unstable:
        alt = ", ".join(f"{c['label']} ({pct(c['share'])})" for c in stab["alternatives"][:6])
        lines.append("- Unstable (do not read as findings): "
                     + ", ".join(f"{c['label']} ({pct(c['share'])})" for c in unstable)
                     + (f". Often chosen instead: {alt}." if alt else "."))
    stage_parts = []
    for s in STAGES:
        st = fs["stages"]["by_stage"][s]["stability"]
        names = [f"{c['label']}{'' if c['share'] >= st['threshold'] else '*'}" for c in st["claims"]]
        stage_parts.append(f"{s}: {', '.join(names)}")
    lines.append(f"- By stage (top {fs['stages']['by_stage']['early']['stability']['k']} per stage, * = unstable): "
                 + "; ".join(stage_parts) + ".")
    return lines


# ---------------------------------------------------------------------- tables

def feature_set_section(name: str, fs: dict) -> list[str]:
    m = fs["models"]
    out = [f"## {FEATURE_SET_TITLES.get(name, name)}", ""]
    out += [f"Fields: {fs['fields']} varying ({fs['dropped_constant']} constant dropped). {fs['games']} games on "
            f"{fs['boards']} boards, {fs['rows']} rows. Evaluation: {fs['evaluation']}. Full model: ridge logistic, "
            f"lambda chosen on val per fold ({', '.join(str(x) for x in fs['full_model']['lambda_folds'])}; main fit "
            f"{fs['full_model']['lambda_main']}). Selection: {fs['selection']}. {fs['seconds']:.0f}s.", ""]
    out += ["### Models (cross-fitted test log loss; Δ vs full with a 95% board-bootstrap CI; val = mean over folds)", ""]
    rows = []
    order = ["constant", "own_vp", "full"] + [f"pls_d{p['d']}" for p in fs["curve"]["pls"]] + [
        f"l1_k{c['k']}" for c in fs["curve"]["l1"]] + [f"top_k{k}" for k in (1, 2, 4, 8, 16) if f"top_k{k}" in m]
    for key in order:
        if key in m:
            x = m[key]
            rows.append([key, num(x["val"]), num(x["test"]), pct(x["recovery"], 1), pct(x["recovery_beyond_vp"], 1),
                         ci(x["minus_full"]) if key != "full" else "—"]
                        + [num(x["stage"][s]) for s in STAGES])
    out += table(["model", "val", "test", "recovery", "beyond own VP", "Δ vs full", "early", "mid", "late"], rows)
    out += ["", "Recovery = (L_constant − L) / (L_constant − L_full); beyond own VP = (L_ownVP − L) / (L_ownVP − L_full).",
            "", "### Forward selection (the information curve over k)", ""]
    out += [fs["curve"]["note"] + ".", ""]
    out += table(["k", "added field (main fit)", "val gain", "test", "recovery"],
                 [[c["k"], f"`{c['field']}`", f"{c['marginal_val_gain']:+.4f}", num(c["test"]), pct(c["recovery"], 1)]
                  for c in fs["curve"]["k"]])
    out += ["", "L1 path (L2 refit on the support): " + "; ".join(
        f"k≤{c['k']} ({c['nnz']} fields) {pct(c['recovery'], 1)}" for c in fs["curve"]["l1"]), ""]
    stab = fs["stability"]
    out += [f"### Stability of the top {stab['k']} ({stab['resamples']} board-bootstrap refits of the selection)", ""]
    out += table(["field", "in top-k", "rank 90% interval", "claim"],
                 [[f"`{c['field']}`", pct(c["share"]), f"{c['rank_lo']}–{_rank(c['rank_hi'], stab['k'])}",
                   "stable" if c["share"] >= stab["threshold"] else "UNSTABLE"] for c in stab["claims"]]
                 + [[f"`{c['field']}`", pct(c["share"]), f"{c['rank_lo']}–{_rank(c['rank_hi'], stab['k'])}",
                     "not in main top-k"] for c in stab["alternatives"]])
    out += ["", "### Groups", ""]
    out += table(["group", "fields", "lost when removed", "Δ loss when removed [95% CI]", "draws where removal hurts",
                  "rank 90% interval", "alone recovers"] + [f"lost ({s})" for s in STAGES],
                 [[g["group"], g["fields"], pct(g["unique"], 1), ci(g["loss_increase"]), pct(g["share_draws_hurts"]),
                   f"{g['rank_lo']}–{g['rank_hi']}", pct(g["alone"], 1)] + [pct(g["stage_unique"][s], 1) for s in STAGES]
                  for g in fs["groups"]])
    out += ["", "Group claims are paired board-bootstrap draws over the cross-fitted games with the fits held fixed (refit noise "
            "is not included; the field-selection stability above does include it).", "",
            "### PLS components (x-weights on standardised fields; sign oriented so + raises the win chance)", ""]
    out += table(["component", "top weights", "top-5 weight share", "weight share by group"],
                 [[c["component"], ", ".join(f"{t['label']} {t['weight']:+.2f}" for t in c["top"]),
                   pct(c["top5_weight_share"]), ", ".join(f"{g} {pct(v)}" for g, v in list(c["group_share"].items())[:4])]
                  for c in fs["pls_components"]])
    out += ["", "### By stage", "", "Cutpoints (train round terciles): " + ", ".join(
        f"{s} {fs['stages']['cutpoints'][s]}" for s in STAGES) + ".", ""]
    rows = []
    for s in STAGES:
        block = fs["stages"]["by_stage"][s]
        st = block["stability"]
        rows.append([s, num(block["full_gain"]), ", ".join(f"`{c['field']}` {pct(c['share'])}" for c in st["claims"])])
    stage_k = fs["stages"]["by_stage"]["early"]["stability"]["k"]
    out += table(["stage", "full-model gain (nats)", f"top {stage_k} fields (share of refits in the stage top {stage_k})"],
                 rows)
    return out + [""]


def _rank(hi: int, k: int) -> str:
    return f">{k}" if hi > k else str(hi)


def format_report(result: dict) -> str:
    run = result["run"]
    ext = result["extraction"]
    lines = [f"# State compression: {run['name']}", "",
             f"Run `{run['path']}` ({run['scenario']}, {run['players']} players"
             f"{', C&K' if run.get('cities_knights') else ''}; lineup {', '.join(run.get('lineup') or [])}).",
             f"Win prediction from one seat's own view at sampled turn starts: {ext['games']} games, {ext['rows']} rows "
             f"(≤ {ext['rows_per_game']} per game). Cross-fitted by board: every loss below is on boards the model "
             "did not see. Exploratory analysis, not a confirmatory test.", "", "## In plain language", ""]
    for name, fs in result["feature_sets"].items():
        lines += [f"**{FEATURE_SET_TITLES.get(name, name)}**", ""] + summary_lines(fs) + [""]
    lines += [f"Reading guide: a *stable* claim is a field that lands in the top {TOP_K} in at least 80% of "
              "refits on resampled boards; an unstable one depends on which boards were sampled and is likely "
              "interchangeable with correlated fields. Group shares do not add up to 100%: groups overlap in what "
              "they know.", ""]
    if ext["dropped"]:
        lines += [f"**Warning:** {len(ext['dropped'])} games did not re-walk to their stored outcome and were left out "
                  f"(first: {ext['dropped'][0]}).", ""]
    for name, fs in result["feature_sets"].items():
        lines += feature_set_section(name, fs)
    lines += ["## Extraction", ""]
    lines += [f"- Finished games {ext['finished_games']}, used {ext['games']} (skipped: {ext['skipped']}; "
              f"max games {ext['max_games']}; dropped after re-walk {len(ext['dropped'])}).",
              f"- Rows: {ext['rows_per_game'] // run['players']} turn starts per game (one random turn in each equal "
              "slice of the game) × every seat; float32; labels win / final VP / VP gained over 5 rounds "
              f"(this report fits win only). Extract {ext['seconds']}s, cache {ext.get('cache')}.",
              f"- Total {result['seconds']}s; peak memory {result.get('peak_memory_mb')} MB (this process) / "
              f"{result.get('peak_children_memory_mb')} MB (largest worker)."]
    return "\n".join(lines) + "\n"


def write(out: Path, result: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "compression.json", result)
    (out / "COMPRESSION.md").write_text(format_report(jsonable(result)))
