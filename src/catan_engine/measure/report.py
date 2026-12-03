"""MEASURE.md / MAPS.md / POWER.md text and NaN-safe JSON (``compression.report`` helpers)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..compression.report import jsonable, table, write_json


def pp(x: float | None, digits: int = 1, sign: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:+.{digits}f}" if sign else f"{100 * x:.{digits}f}"


def val(x: float | None, metric: str, digits: int = 2) -> str:
    if x is None:
        return "n/a"
    return pp(x) + "pp" if metric == "win" else f"{x:.{digits}f}"


def se(x: float | None, metric: str) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.2f}pp" if metric == "win" else f"{x:.3f}"


def _ci(d: dict, metric: str) -> str:
    if d.get("mean") is None:
        return "n/a"
    if metric == "win":
        return f"{pp(d['mean'])}pp [{pp(d['lo'])}, {pp(d['hi'])}]"
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def factor(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}x"


def estimate_lines(r: dict[str, Any]) -> list[str]:
    run = r["run"]
    lines = [f"# Measurement: {run['name']}", "",
             f"Run `{run['path']}` ({run['scenario']}{' + C&K' if run['cities_knights'] else ''}, "
             f"{run['players']} players, lineup {', '.join(run['lineup'])}).", "",
             f"- Treatment point: **{r['treatment_point']}** (declared; the arms are assumed identical before it).",
             f"- Covariates used: {', '.join(r['covariates']) or 'none'}"
             + (f" (state features: {r['state_features']})" if r.get("state_features") else ""),
             f"- Games: {r['games']} of {r['finished_games']} completed"
             + (f" ({len(r['dropped'])} dropped: replay did not re-walk)" if r["dropped"] else ""), ""]
    lines += ["## In plain language", ""]
    for metric, block in r["metrics"].items():
        for e in block["estimates"]:
            vr = e["variance_reduction"]
            lines.append(f"- **{e['policy']}** ({e['quantity']}): naive {_ci(e['naive'], metric)}, adjusted "
                         f"{_ci(e['adjusted'], metric)}. Variance reduction {factor(vr)}"
                         + (f": these {e['games']} games are worth about {e['equivalent_games']} naive games."
                            if e.get("equivalent_games") else ".")
                         + ("" if e["balance"]["ok"] else
                            " **Balance check failed**: the covariates differ between this policy's seats and "
                            "the others, so the treatment point is probably later than the real one."))
    lines.append("")
    for metric, block in r["metrics"].items():
        lines += [f"## {metric}", "", f"Covariate model: {block['model'].get('model')} "
                  f"({block['model'].get('fields', 0)} fields, {block['model'].get('folds', '-')} board folds), "
                  f"out-of-fold R2 {block['model'].get('oos_r2') if block['model'].get('oos_r2') is None else round(block['model']['oos_r2'], 4)}.", ""]
        lines += table(["policy", "naive", "adjusted", "SE naive", "SE adj", "variance x", "equiv. games",
                        "balance (should be 0)"],
                       [[e["policy"], _ci(e["naive"], metric), _ci(e["adjusted"], metric),
                         se(e["naive"]["se"], metric), se(e["adjusted"]["se"], metric),
                         factor(e["variance_reduction"]), e.get("equivalent_games") or "n/a",
                         _ci(e["balance"], metric) + ("" if e["balance"]["ok"] else " FAIL")]
                        for e in block["estimates"]])
        lines.append("")
    if r.get("by_point"):
        lines += ["## Variance reduction by treatment point (win)", "",
                  "What each earlier point's legal covariates would buy on this run. Only the declared point and "
                  "earlier ones are valid for this run's arms.", ""]
        lines += table(["point", "covariates", "policy", "adjusted", "variance x", "equiv. games", "R2"],
                       [[p["point"], ", ".join(p["covariates"]) or "none", e["policy"], _ci(e["adjusted"], "win"),
                         factor(e["variance_reduction"]), e.get("equivalent_games") or "n/a",
                         "n/a" if p["oos_r2"] is None else f"{p['oos_r2']:.4f}"]
                        for p in r["by_point"] for e in p["estimates"]])
        lines.append("")
    if r.get("power"):
        lines += power_lines(r["power"])
    lines += ["## Method", "",
              "Adjusted = mean over the policy's seats of (Y - m(X)) + mean over all seats of m(X), with m "
              "cross-fitted on other board folds from covariates legal at the treatment point (docs: "
              "`catan_engine.measure`). CIs resample whole boards; variance x = naive / adjusted board-clustered "
              "variance; equivalent games = games x that factor.", ""]
    return lines


def power_lines(p: dict[str, Any]) -> list[str]:
    lines = [f"## Power (alpha {p['alpha']}, power {p['power']})", "",
             "Games needed for one run to detect the effect on a policy's excess (and per arm for two independent "
             "runs compared), from this run's board-clustered variance.", ""]
    rows = []
    for policy, entries in p["policies"].items():
        for e in entries:
            rows.append([policy, pp(e["effect"]) + "pp", e["naive"] or "n/a", e["adjusted"] or "n/a",
                         e["naive_two_runs"] or "n/a", e["adjusted_two_runs"] or "n/a"])
    lines += table(["policy", "effect", "naive games", "adjusted games", "naive / arm (2 runs)",
                    "adjusted / arm (2 runs)"], rows)
    return lines + [""]


def maps_lines(r: dict[str, Any]) -> list[str]:
    lines = [f"# Map axes: {r['scenario']} ({r['boards']} distinct boards)", "",
             f"Board features ({len(r['features'])}): {', '.join(r['features'])}.", "",
             "## Axes", "", "Principal components of the standardised board features, named by their largest "
             f"loadings. Stability: share of {r['boots']} board-bootstrap refits with a matching axis "
             f"(|cos| >= {r['cosine']}); stable at >= {r['stable_share']}.", ""]
    lines += table(["axis", "name", "variance", "top loadings", "stability"],
                   [[a["axis"], a["name"], f"{100 * a['variance_share']:.0f}%",
                     ", ".join(f"{t['label']} {t['loading']:+.2f}" for t in a["top"]),
                     f"{a['stability']:.2f}{'' if a['stable'] else ' (unstable)'}"] for a in r["axes"]])
    lines.append("")
    for run in r["runs"]:
        lines += [f"## {run['name']} ({run['boards']} boards, {run['games']} games)", "",
                  "Change per +1 SD of each axis (joint regression over boards); `holds` = Bonferroni CI excludes 0.",
                  ""]
        rows = []
        for effect, block in run["effects"].items():
            for a, s in zip(r["axes"], block["axes"]):
                rows.append([effect, f"{a['axis']}: {a['name']}", f"{pp(s['slope'])}pp [{pp(s['lo'])}, {pp(s['hi'])}]",
                             f"{s['sign_share']:.2f}", "yes" if s["holds"] else "no",
                             " / ".join(pp(t) for t in s["terciles"])])
        lines += table(["effect", "axis", "slope (pp per SD)", "sign share", "holds",
                        "low / mid / high tercile (pp)"], rows)
        lines.append("")
    return lines


def write(out: Path, stem: str, result: dict[str, Any], lines: list[str]) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{stem.lower()}.json", result)
    (out / f"{stem}.md").write_text("\n".join(lines))


__all__ = ["jsonable", "write", "estimate_lines", "maps_lines", "power_lines"]
