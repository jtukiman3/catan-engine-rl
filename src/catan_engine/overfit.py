"""Overfitting audit: board-seed ledger, reserved holdout boards, generalization report, audit spec templates.

docs/EXPERIMENTS.md, "Overfitting audit". Nothing here plays games: the ledger reads specs, the run index and
the holdout ledger; the report reads finished run directories (and the luck cache); the templates only write
specs.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import experiments
from .seafarers_maps import SCENARIO_METADATA, supports_random_board

# Reserved holdout namespace: a spec with "purpose": "holdout" must take boards.seed from this range and
# every other spec must stay out of it. Board and dice seeds are sha256(boards.seed | label), so two specs
# share boards only through the same boards.seed (or a 48-bit collision): reserving the base seed reserves
# the boards.
HOLDOUT_SEED_MIN = 9_000_000_000_000
HOLDOUT_SEED_MAX = 10_000_000_000_000  # exclusive
PURPOSES = ("exploration", "pilot", "tuning", "dev", "official", "holdout")
SPECS_DIR = experiments.ROOT / "experiments" / "specs"
# Holdout consumption: one line per holdout spec (and candidate version) that started playing. Committed.
HOLDOUT_LEDGER = experiments.ROOT / "experiments" / "holdout-ledger.jsonl"
SEAFARERS_MAPS = ("new-shores", "four-islands", "fog-islands", "oceania", "through-the-desert")
MCTS = "catan_engine.expansion_mcts:SearchPolicy"


def is_holdout_seed(seed: Any) -> bool:
    return type(seed) is int and HOLDOUT_SEED_MIN <= seed < HOLDOUT_SEED_MAX


def validate_purpose(spec: dict[str, Any]) -> list[str]:
    """``purpose`` / ``candidate`` rules and the reserved holdout seed range (part of ``experiments.validate``)."""
    errors = []
    purpose = spec.get("purpose")
    if "purpose" in spec and purpose not in PURPOSES:
        errors.append(f"purpose must be one of {', '.join(PURPOSES)}")
    seed = (spec.get("boards") or {}).get("seed") if isinstance(spec.get("boards"), dict) else None
    if purpose == "holdout":
        candidate = spec.get("candidate")
        lineup = spec.get("lineup") if isinstance(spec.get("lineup"), list) else []
        if not isinstance(candidate, str) or candidate not in lineup:
            errors.append("a holdout spec needs candidate: the lineup entry whose boards must be fresh")
        if type(seed) is int and not is_holdout_seed(seed):
            errors.append(f"a holdout spec takes boards.seed from the reserved range "
                          f"[{HOLDOUT_SEED_MIN}, {HOLDOUT_SEED_MAX}) (experiments audit-specs picks one)")
    else:
        lineup = spec.get("lineup") if isinstance(spec.get("lineup"), list) else []
        if "candidate" in spec and (not isinstance(spec["candidate"], str) or spec["candidate"] not in lineup):
            errors.append("candidate must be one of the lineup entries")
        if is_holdout_seed(seed):
            errors.append(f"boards.seed {seed} is in the reserved holdout range [{HOLDOUT_SEED_MIN}, "
                          f"{HOLDOUT_SEED_MAX}); only a spec with purpose holdout may use it")
    return errors


# ---------------------------------------------------------------------------
# Board units and the ledger
# ---------------------------------------------------------------------------

def _mode(spec: dict[str, Any]) -> str:
    scenario = spec["rules"]["scenario"]
    return spec["boards"].get("mode") or ("random" if scenario == "base" else "scenario")


def board_units(spec: dict[str, Any]) -> list[str]:
    """The spec's boards, exactly as ``experiments.expand`` derives them, one key per board index.

    Random boards: ``<scenario>|board:<board seed>``. A ``scenario`` layout is the same printed map in every
    game, so there the reusable unit is the game seed (dice, decks, fog, ports): ``<scenario>|game:<seed>``,
    one per board index and dice seed. Keys ignore the player count and C&K, which a conservative ledger
    counts as the same board (3 and 4 players share the base layout).
    """
    scenario, base = spec["rules"]["scenario"], spec["boards"]["seed"]
    count, dice = spec["boards"]["count"], spec.get("dice_per_board", 1)
    units = []
    if _mode(spec) == "random":
        used: set[int] = set()
        for board in range(count):
            units.append(f"{scenario}|board:{experiments._derive(base, f'board|{board}', used)}")
    else:
        used = set()
        for board in range(count):
            for die in range(dice):
                units.append(f"{scenario}|game:{experiments._derive(base, f'dice|{board}|{die}', used)}")
    return units


def _entry(spec: dict[str, Any], source: str, path: str, hashes: dict[str, str] | None = None) -> dict[str, Any]:
    rules = spec["rules"]
    return {"name": spec.get("name"), "source": source, "path": path, "purpose": spec.get("purpose"),
            "candidate": spec.get("candidate"), "scenario": rules["scenario"], "players": rules.get("players"),
            "cities_knights": bool(rules.get("cities_knights", False)), "mode": _mode(spec),
            "seed": spec["boards"]["seed"], "count": spec["boards"]["count"],
            "dice_per_board": spec.get("dice_per_board", 1), "lineup": sorted(set(spec.get("lineup", []))),
            "policy_hashes": dict(sorted((hashes or {}).items()))}


def _usable(spec: Any) -> bool:
    try:
        return (isinstance(spec, dict) and isinstance(spec["rules"]["scenario"], str)
                and type(spec["boards"]["seed"]) is int and type(spec["boards"]["count"]) is int
                and spec["boards"]["count"] > 0)
    except (KeyError, TypeError):
        return False


def collect(*, specs_dir: Path | None = None, index: Path | None = None,
            ledger: Path | None = None) -> list[dict[str, Any]]:
    """Every known use of boards: spec files, runs in the run index (their stored spec), the holdout ledger."""
    specs_dir = specs_dir or SPECS_DIR
    entries = []
    for path in sorted(specs_dir.rglob("*.json")):
        try:
            spec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if _usable(spec):
            entries.append(_entry(spec, "spec", _rel(path)))
    seen = set()
    for item in experiments.read_index(index):
        directory = item.get("directory")
        if not directory or directory in seen:
            continue
        seen.add(directory)
        try:
            spec = json.loads((Path(directory) / "spec.json").read_text())
        except (OSError, ValueError):
            continue
        if _usable(spec):
            hashes = {name: value.get("policy_hash")
                      for name, value in ((spec.get("code") or {}).get("policies") or {}).items()}
            entries.append(_entry(spec, "run", directory, hashes))
    for item in read_holdout_ledger(ledger):
        entries.append({**item, "source": "holdout-ledger"})
    return entries


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(experiments.ROOT))
    except ValueError:
        return str(path)


def same_policy(a: str, b: str) -> bool:
    """One policy by name: equal, or the same factory (``module:factory`` vs ``factory``)."""
    return a == b or a.split(":")[-1] == b.split(":")[-1]


def involves(entry: dict[str, Any], name: str, policy_hash: str | None = None) -> bool:
    return (any(same_policy(policy, name) for policy in entry["lineup"])
            or bool(policy_hash and policy_hash in entry.get("policy_hashes", {}).values()))


def overlap(spec: dict[str, Any], arm: str, entries: list[dict[str, Any]], *, policy_hash: str | None = None,
            exclude: set[str] | None = None) -> dict[str, Any]:
    """Boards of ``spec`` already used by other entries that involved ``arm`` (by name or policy hash).

    ``exclude``: entry names to skip (the spec itself). Returns the shared count and the entries it comes from.
    """
    mine = set(board_units(spec))
    exclude = exclude or set()
    shared: set[str] = set()
    sources = []
    cache: dict[tuple, set[str]] = {}
    for entry in entries:
        if entry["name"] in exclude or not involves(entry, arm, policy_hash):
            continue
        key = (entry["scenario"], entry["mode"], entry["seed"], entry["count"], entry["dice_per_board"])
        if key not in cache:
            cache[key] = set(board_units({"rules": {"scenario": entry["scenario"]},
                                          "boards": {"mode": entry["mode"], "seed": entry["seed"],
                                                     "count": entry["count"]},
                                          "dice_per_board": entry["dice_per_board"]}))
        common = mine & cache[key]
        if common:
            shared |= common
            sources.append({"name": entry["name"], "source": entry["source"], "path": entry["path"],
                            "purpose": entry.get("purpose"), "shared": len(common),
                            "matched_by": "name" if any(same_policy(p, arm) for p in entry["lineup"])
                            else "policy_hash"})
    return {"arm": arm, "policy_hash": policy_hash, "boards": len(mine), "shared": len(shared),
            "sources": sorted(sources, key=lambda s: (-s["shared"], s["name"] or "", s["source"]))}


def read_holdout_ledger(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or HOLDOUT_LEDGER
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def holdout_conflicts(resolved: dict[str, Any], *, specs_dir: Path | None = None, index: Path | None = None,
                      ledger: Path | None = None) -> list[str]:
    """Why a holdout spec may not run: its boards were already used with its candidate.

    Spec files and runs with the same name are the spec itself (or a resume) and are skipped. Holdout ledger
    lines with the same name count unless they consumed the boards for this same candidate version
    (``policy_hash``): re-testing a changed candidate on the same holdout boards is refused.
    """
    candidate = resolved["candidate"]
    policy_hash = resolved["code"]["policies"][candidate]["policy_hash"]
    entries = []
    for entry in collect(specs_dir=specs_dir, index=index, ledger=ledger):
        if entry["name"] == resolved["name"]:
            if entry["source"] != "holdout-ledger":
                continue
            if entry.get("candidate_policy_hash") == policy_hash:
                continue
        entries.append(entry)
    found = overlap(resolved, candidate, entries, policy_hash=policy_hash)
    if not found["shared"]:
        return []
    listed = ", ".join(f"{s['name']} ({s['source']}, {s['shared']} boards)" for s in found["sources"][:6])
    return [f"holdout spec {resolved['name']!r}: {found['shared']} of its {found['boards']} boards were already "
            f"used with candidate {candidate}@{policy_hash}: {listed}; pick a fresh holdout seed "
            "(experiments audit-specs)"]


def record_holdout(stored: dict[str, Any], directory: Path, *, ledger: Path | None = None) -> None:
    """Append the holdout's consumption once per (name, identity)."""
    path = ledger or HOLDOUT_LEDGER
    if any(item.get("name") == stored["name"] and item.get("identity") == stored["identity"]
           for item in read_holdout_ledger(path)):
        return
    candidate = stored["candidate"]
    hashes = {name: value["policy_hash"] for name, value in stored["code"]["policies"].items()}
    git = (stored.get("provenance") or {}).get("git") or {}
    line = {**_entry(stored, "holdout-ledger", _rel(Path(directory)), hashes),
            "identity": stored["identity"], "candidate_policy_hash": hashes[candidate],
            "commit": git.get("commit"), "consumed": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    line.pop("source")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as stream:
        stream.write(json.dumps(line, sort_keys=True) + "\n")


def ledger_groups(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Entries grouped by (scenario, board mode, boards.seed): within a group board i is the same board,
    across groups no board is shared (seeds are sha256 of boards.seed). Counts are board keys: boards, or
    boards x dice seeds for a fixed scenario layout."""
    groups: dict[tuple, dict[str, Any]] = {}
    for entry in entries:
        key = (entry["scenario"], entry["mode"], entry["seed"])
        group = groups.setdefault(key, {"scenario": key[0], "mode": key[1], "seed": key[2], "boards": 0,
                                        "holdout": is_holdout_seed(key[2]), "specs": {}, "policies": set(),
                                        "players": set()})
        units = entry["count"] * (entry["dice_per_board"] if entry["mode"] == "scenario" else 1)
        group["boards"] = max(group["boards"], units)
        group["players"].add(entry["players"])
        group["policies"].update(entry["lineup"])
        spec = group["specs"].setdefault(entry["name"], {"name": entry["name"], "count": units,
                                                         "purpose": entry.get("purpose"), "sources": []})
        spec["count"] = max(spec["count"], units)
        spec["sources"].append(entry["source"])
    out = []
    for group in groups.values():
        out.append({**group, "specs": sorted(group["specs"].values(), key=lambda s: s["name"] or ""),
                    "policies": sorted(group["policies"]), "players": sorted(p for p in group["players"] if p)})
    return sorted(out, key=lambda g: (-len(g["specs"]), g["scenario"], g["seed"]))


def format_ledger(groups: list[dict[str, Any]], *, reused_only: bool = False, policy: str | None = None) -> str:
    shown = [g for g in groups if (not reused_only or len(g["specs"]) > 1)
             and (policy is None or any(same_policy(p, policy) for p in g["policies"]))]
    reused = sum(len(g["specs"]) > 1 for g in groups)
    lines = [f"board ledger: {len(groups)} board-seed groups, {reused} used by several specs "
             "(within a group board i is the same board; groups never share boards)", ""]
    lines += ["| map | mode | boards.seed | boards | players | specs | policies |", "|---|---|---|---|---|---|---|"]
    for g in shown:
        specs = ", ".join(f"{s['name']}" + (f" [{s['purpose']}]" if s["purpose"] else "") + f" ({s['count']})"
                          for s in g["specs"])
        policies = ", ".join(p.split(":")[-1] for p in g["policies"])
        lines.append(f"| {g['scenario']} | {g['mode']}{' HOLDOUT' if g['holdout'] else ''} | {g['seed']} | "
                     f"{g['boards']} | {','.join(map(str, g['players']))} | {specs} | {policies} |")
    return "\n".join(lines) + "\n"


def format_check(spec: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [f"ledger check: {spec.get('name')} ({spec['rules']['scenario']}, boards.seed {spec['boards']['seed']}, "
             f"{len(board_units(spec))} boards)"]
    for result in results:
        tag = result["arm"] + (f"@{result['policy_hash']}" if result["policy_hash"] else "")
        lines.append(f"- {tag}: {result['shared']} of {result['boards']} boards already used with this policy"
                     + (" (fresh)" if not result["shared"] else ""))
        for source in result["sources"]:
            lines.append(f"    {source['name']} [{source['source']}{', ' + source['purpose'] if source['purpose'] else ''}"
                         f", by {source['matched_by']}]: {source['shared']} boards ({source['path']})")
    return "\n".join(lines) + "\n"


def check_spec(spec: dict[str, Any], *, arms: list[str] | None = None, hashes: bool = True,
               specs_dir: Path | None = None, index: Path | None = None,
               ledger: Path | None = None) -> list[dict[str, Any]]:
    """``ledger --check``: per arm (default: the candidate, else every distinct lineup policy) the overlap
    of the spec's boards with other specs and runs that involved it."""
    arms = arms or ([spec["candidate"]] if spec.get("candidate") else sorted(set(spec["lineup"])))
    policy_hashes: dict[str, str] = {}
    if hashes:
        rules = spec["rules"]
        probe = {"backend": spec.get("backend", "python"), "scenario": rules["scenario"],
                 "players": rules["players"], "cities_knights": rules.get("cities_knights", False)}
        names = [arm for arm in arms if arm in spec["lineup"]]
        found = experiments.policy_hashes(names, probe, []) if names else {}
        policy_hashes = {name: value["policy_hash"] for name, value in found.items()}
    entries = collect(specs_dir=specs_dir, index=index, ledger=ledger)
    return [overlap(spec, arm, entries, policy_hash=policy_hashes.get(arm), exclude={spec.get("name")})
            for arm in arms]


# ---------------------------------------------------------------------------
# Generalization report
# ---------------------------------------------------------------------------

CONFIG_KEYS = {"name", "candidate", "control", "cells", "luck", "cache_dir", "rule"}
CELL_KEYS = {"name", "axis", "runs", "arm", "control", "arm_positions", "control_positions"}
RULE_KEYS = {"metric", "holdout_ci_lower_above", "overfit_at_or_below"}
METRICS = ("win_raw", "win_adj", "vp_raw", "vp_adj")
DEFAULT_RULE = {"metric": "win_raw", "holdout_ci_lower_above": 0.0, "overfit_at_or_below": 0.0}
AXIS_RE = re.compile(r"^(dev|holdout_boards|opponent:.+|players:\d+|map:.+|other:.+)$")


def rule_text(rule: dict[str, Any]) -> str:
    m, lo, od = rule["metric"], rule["holdout_ci_lower_above"], rule["overfit_at_or_below"]
    return (f"metric {m} (arm - control). OVERFIT if the holdout_boards point estimate <= {od:g}; else "
            f"GENERALIZES if the holdout_boards 95% CI lower bound > {lo:g} and no cell is significantly "
            f"negative (CI upper < 0); else FRAGILE (holdout CI covers {lo:g}, or some cell is significantly "
            "negative).")


def validate_config(config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["the config must be a JSON object"]
    errors = [f"unknown key {key!r}" for key in sorted(set(config) - CONFIG_KEYS)]
    if not isinstance(config.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config["name"]):
        errors.append("name must be letters, digits, '.', '_' or '-'")
    for key in ("candidate", "control"):
        if key in config and not isinstance(config[key], str):
            errors.append(f"{key} must be a policy name")
    rule = config.get("rule", {})
    if not isinstance(rule, dict):
        errors.append("rule must be an object")
    else:
        errors += [f"unknown rule key {key!r}" for key in sorted(set(rule) - RULE_KEYS)]
        if rule.get("metric", "win_raw") not in METRICS:
            errors.append(f"rule.metric must be one of {', '.join(METRICS)}")
        for key in ("holdout_ci_lower_above", "overfit_at_or_below"):
            if key in rule and not isinstance(rule[key], (int, float)):
                errors.append(f"rule.{key} must be a number")
        if str(rule.get("metric", "")).endswith("_adj") and config.get("luck") is False:
            errors.append("an adjusted metric needs luck: true")
    cells = config.get("cells")
    if not isinstance(cells, list) or not cells:
        return errors + ["cells must be a non-empty list"]
    names = []
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errors.append(f"cell {i} must be an object")
            continue
        errors += [f"cell {i}: unknown key {key!r}" for key in sorted(set(cell) - CELL_KEYS)]
        names.append(cell.get("name"))
        if not isinstance(cell.get("name"), str) or not cell["name"]:
            errors.append(f"cell {i}: name is required")
        if not isinstance(cell.get("axis"), str) or not AXIS_RE.match(cell["axis"]):
            errors.append(f"cell {i}: axis must be dev, holdout_boards, opponent:<name>, players:<n>, map:<name> "
                          "or other:<label>")
        runs = cell.get("runs")
        if not isinstance(runs, list) or not runs or not all(isinstance(r, str) for r in runs):
            errors.append(f"cell {i}: runs must be a list of run directories")
        for side in ("arm", "control"):
            if f"{side}_positions" in cell:
                if not (isinstance(cell[f"{side}_positions"], list)
                        and all(type(p) is int for p in cell[f"{side}_positions"])):
                    errors.append(f"cell {i}: {side}_positions must be a list of lineup indices")
            elif not isinstance(cell.get(side, config.get("candidate" if side == "arm" else "control")), str):
                errors.append(f"cell {i}: no {side} (give {side}, {side}_positions or the top-level "
                              f"{'candidate' if side == 'arm' else 'control'})")
    if len(set(names)) != len(names):
        errors.append("cell names must be distinct")
    axes = [c.get("axis") for c in cells if isinstance(c, dict)]
    for axis in ("dev", "holdout_boards"):
        if axes.count(axis) != 1:
            errors.append(f"exactly one cell must have axis {axis} (pool several runs inside it)")
    return errors


def _row_unit(scenario: str, row: dict[str, Any]) -> str:
    return f"{scenario}|board:{row['board_seed']}" if row.get("board_seed") is not None \
        else f"{scenario}|game:{row['seed']}"


def _zero_luck(n: int) -> dict[str, Any]:
    from . import luck
    return {"terms": {t: [0.0] * n for t in luck.TERMS}, "cards": [0.0] * n, "vp": [0.0] * n, "verified": True}


def _selector(cell: dict[str, Any], config: dict[str, Any], side: str, lineup: list[str]) -> dict[str, Any] | None:
    """A ``luck.seat_games`` group for one run, or None when that run has no such policy."""
    from . import luck
    if f"{side}_positions" in cell:
        return {"positions": list(cell[f"{side}_positions"])}
    name = cell.get(side) or config.get("candidate" if side == "arm" else "control")
    try:
        return {"policy": luck._resolve_policy_name(name, lineup)}
    except ValueError:
        return None


NOBODY = {"positions": []}


def cell_records(cell: dict[str, Any], config: dict[str, Any], *, base: Path, use_luck: bool,
                 cache_dir: Path | None, workers: int = 1
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
    """Seat-game records of one cell (all its runs), clustered by board key so runs on the same boards pair.

    Returns (raw records: every decided game, luck records: the games whose luck replay verified, or None
    without luck, info). Raw differences never depend on whether a replay could be re-run.
    """
    from . import luck
    raw, lucky, units = [], [], set()
    info = {"runs": [], "luck_errors": 0, "games": 0, "luck_games": 0}

    def relabel(found, unit_of, run_name):
        for record in found:
            record["board"] = unit_of[record["task_id"]]
            record["task_id"] = f"{run_name}|{record['task_id']}"
        return found

    for run in cell["runs"]:
        directory = Path(run) if Path(run).is_absolute() else base / run
        spec = json.loads((directory / "spec.json").read_text())
        lineup, scenario = spec["lineup"], spec["rules"]["scenario"]
        rows = luck.read_slim_rows(directory)
        arm, control = _selector(cell, config, "arm", lineup), _selector(cell, config, "control", lineup)
        if arm and control and arm == control:
            raise ValueError(f"cell {cell['name']}: arm and control are the same policy in {directory}")
        # Cluster = the board key of the task (board seed; game seed for a fixed layout, one per dice index),
        # the same unit as board_units().
        unit_of = {row["task_id"]: _row_unit(scenario, row) for row in rows}
        units.update(unit_of.values())
        groups = (arm or NOBODY, control or NOBODY)
        zero = {row["task_id"]: _zero_luck(len(lineup)) for row in rows}
        found = relabel(luck.seat_games([(directory.name, rows, zero, lineup)], *groups), unit_of, directory.name)
        raw += found
        info["games"] += len({r["task_id"] for r in found})
        if use_luck:
            lucks = luck.run_luck(directory, Path(cache_dir) / f"{directory.name}.luck.jsonl.gz", workers=workers)
            bad = [row["task_id"] for row in rows if row["task_id"] in lucks
                   and "error" not in lucks[row["task_id"]] and not lucks[row["task_id"]].get("verified")]
            if bad:
                raise ValueError(f"cell {cell['name']}: {len(bad)} replay(s) in {directory} did not reproduce "
                                 "under this code; use the recording code tree or luck: false")
            info["luck_errors"] += sum(1 for v in lucks.values() if "error" in v)
            adjusted = relabel(luck.seat_games([(directory.name, rows, lucks, lineup)], *groups), unit_of,
                               directory.name)
            lucky += adjusted
            info["luck_games"] += len({r["task_id"] for r in adjusted})
        info["runs"].append({"directory": str(directory), "name": spec.get("name"), "lineup": lineup,
                             "scenario": scenario, "players": spec["rules"]["players"],
                             "arm": arm, "control": control, "seat_games": len(found)})
    info["units"] = units
    return raw, (lucky if use_luck else None), info


def _stat(block: dict[str, Any]) -> dict[str, Any]:
    return {"arm": block["arm"], "control": block["control"], "diff": block["diff"], "ci": block["ci"],
            "se": block["se"]}


def _both_groups(records: list[dict[str, Any]], what: str) -> None:
    groups = {r["group"] for r in records}
    if groups != {"arm", "control"}:
        raise ValueError(f"{what} needs both arm and control seat-games, found {sorted(groups) or 'none'}")


def cell_stats(raw: list[dict[str, Any]], lucky: list[dict[str, Any]] | None, *, seed: int
               ) -> tuple[dict[str, Any], dict]:
    """Raw arm - control win rate and final VP over every decided game, adjusted ones over the games with
    verified luck; board-bootstrap CIs (same seed, so the same board draws where the boards agree)."""
    from . import luck
    import numpy as np
    _both_groups(raw, "a cell")
    boot = luck.board_bootstrap(raw, {"win_raw": np.array([r["win"] for r in raw]),
                                      "vp_raw": np.array([r["vp"] for r in raw])}, seed=seed)
    draws = dict(boot["_boot"])
    stats = {"win_raw": _stat(boot["win_raw"]), "win_adj": None, "vp_raw": _stat(boot["vp_raw"]),
             "vp_adj": None, "ess_multiplier_win": None, "meta": boot["_meta"]}
    if lucky is not None:
        _both_groups(lucky, "the luck-adjusted fit")
        result = luck.luck_adjusted(lucky, seed=seed, keep_draws=True)
        adjusted = result.pop("_draws")
        draws.update(win_adj=adjusted["win_adj"], vp_adj=adjusted["vp_adj"])
        stats.update(win_adj=_stat(result["win"]["adjusted"]), vp_adj=_stat(result["vp"]["adjusted"]),
                     ess_multiplier_win=result["win"]["ess_multiplier"])
    return stats, draws


def classify(stat: dict[str, Any]) -> str:
    return "holds" if stat["ci"][0] > 0 else "negative" if stat["ci"][1] < 0 else "null"


def shrinkage(holdout: dict[str, Any], dev: dict[str, Any], holdout_draws: Any, dev_draws: Any) -> dict[str, Any]:
    """holdout effect / dev effect, with a percentile CI from the two cells' independent bootstraps.

    Undefined when the dev effect is not positive. When more than 2.5% of dev draws are <= 0 the ratio is
    unbounded on one side and the CI is not reported.
    """
    import numpy as np
    if dev["diff"] <= 0:
        return {"point": None, "ci": None, "note": "dev effect is not positive: shrinkage undefined"}
    dev_draws, holdout_draws = np.asarray(dev_draws), np.asarray(holdout_draws)
    nonpositive = float(np.mean(dev_draws <= 0))
    point = holdout["diff"] / dev["diff"]
    if nonpositive > 0.025:
        return {"point": point, "ci": None, "dev_draws_nonpositive": nonpositive,
                "note": "dev CI reaches 0: the ratio's CI is unbounded"}
    # The few (< 2.5%) draws with a non-positive dev effect have no meaningful ratio: send them to the tail
    # their holdout draw points to (+inf, -inf, or 0 for 0/0) so they cannot move the interior percentiles.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dev_draws > 0, holdout_draws / np.where(dev_draws > 0, dev_draws, 1.0),
                         np.sign(holdout_draws) * np.inf)
    ratio = np.nan_to_num(ratio, nan=0.0, posinf=np.inf, neginf=-np.inf)
    return {"point": point, "ci": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
            "dev_draws_nonpositive": nonpositive, "note": None}


def verdict(cells: list[dict[str, Any]], rule: dict[str, Any]) -> dict[str, Any]:
    metric = rule["metric"]
    holdout = next(c for c in cells if c["axis"] == "holdout_boards")[metric]
    negative = [c["name"] for c in cells if c[metric]["ci"][1] < 0]
    if holdout["diff"] <= rule["overfit_at_or_below"]:
        label, why = "OVERFIT", f"holdout point estimate {holdout['diff']:+.4f} <= {rule['overfit_at_or_below']:g}"
    elif holdout["ci"][0] > rule["holdout_ci_lower_above"] and not negative:
        label, why = "GENERALIZES", f"holdout CI lower {holdout['ci'][0]:+.4f} > {rule['holdout_ci_lower_above']:g}" \
                                    " and no cell significantly negative"
    else:
        reasons = []
        if holdout["ci"][0] <= rule["holdout_ci_lower_above"]:
            reasons.append(f"holdout CI [{holdout['ci'][0]:+.4f}, {holdout['ci'][1]:+.4f}] covers "
                           f"{rule['holdout_ci_lower_above']:g}")
        if negative:
            reasons.append(f"significantly negative: {', '.join(negative)}")
        label, why = "FRAGILE", "; ".join(reasons)
    return {"verdict": label, "reason": why}


def generalization(config: dict[str, Any], *, base: Path | None = None, workers: int = 1) -> dict[str, Any]:
    errors = validate_config(config)
    if errors:
        raise experiments.SpecError(errors)
    base = base or experiments.ROOT
    rule = {**DEFAULT_RULE, **config.get("rule", {})}
    use_luck = config.get("luck", True)
    cache_dir = Path(config.get("cache_dir") or experiments.ROOT / "work" / "luck")
    if not cache_dir.is_absolute():
        cache_dir = base / cache_dir
    metric = rule["metric"]
    cells, draws, units = [], {}, {}
    for i, cell in enumerate(config["cells"]):
        raw, lucky, info = cell_records(cell, config, base=base, use_luck=use_luck, cache_dir=cache_dir,
                                        workers=workers)
        try:
            stats, cell_draws = cell_stats(raw, lucky, seed=experiments.BOOTSTRAP_SEED + i)
        except ValueError as error:
            raise ValueError(f"cell {cell['name']}: {error}") from None
        units[cell["name"]] = info.pop("units")
        draws[cell["name"]] = cell_draws
        cells.append({"name": cell["name"], "axis": cell["axis"], **stats, "games": info["games"],
                      "luck_games": info["luck_games"] if use_luck else None,
                      "boards": stats["meta"]["boards"], "runs": info["runs"],
                      "luck_errors": info["luck_errors"], "status": None, "overlap_with_dev": None})
    dev = next(c for c in cells if c["axis"] == "dev")
    holdout = next(c for c in cells if c["axis"] == "holdout_boards")
    for cell in cells:
        cell["status"] = classify(cell[metric])
        shared = len(units[cell["name"]] & units[dev["name"]])
        cell["overlap_with_dev"] = {"shared_boards": shared, "boards": len(units[cell["name"]]),
                                    "fraction": shared / len(units[cell["name"]]) if units[cell["name"]] else None}
    draw_key = metric
    shrink = shrinkage(holdout[metric], dev[metric], draws[holdout["name"]][draw_key], draws[dev["name"]][draw_key])
    if holdout["overlap_with_dev"]["shared_boards"]:
        shrink["warning"] = (f"the holdout cell shares {holdout['overlap_with_dev']['shared_boards']} boards with "
                             "the dev cell: not a holdout, and the two bootstraps are not independent")
    worst = min(cells, key=lambda c: c[metric]["diff"])
    summary = {"holds": [c["name"] for c in cells if c["status"] == "holds"],
               "null": [c["name"] for c in cells if c["status"] == "null"],
               "negative": [c["name"] for c in cells if c["status"] == "negative"],
               "worst": {"name": worst["name"], "axis": worst["axis"], "diff": worst[metric]["diff"],
                         "ci": worst[metric]["ci"]},
               "shrinkage": shrink}
    return {"name": config["name"], "candidate": config.get("candidate"), "control": config.get("control"),
            "rule": rule, "rule_text": rule_text(rule), "luck": use_luck,
            "bootstrap": {"draws": experiments.BOOTSTRAP_DRAWS, "seed": f"{experiments.BOOTSTRAP_SEED} + cell index",
                          "clusters": "board (board seed, or the game seed of a scenario layout)"},
            **verdict(cells, rule), "summary": summary, "cells": cells}


def _pp(value: float | None, metric: str) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:+.1f}pp" if metric.startswith("win") else f"{value:+.2f}"


def _ci(ci: list[float] | None, metric: str) -> str:
    if not ci:
        return "n/a"
    scale, unit = (100, "") if metric.startswith("win") else (1, "")
    return f"[{scale * ci[0]:+.1f}, {scale * ci[1]:+.1f}]" if scale == 100 else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def format_generalization(result: dict[str, Any]) -> str:
    metric = result["rule"]["metric"]
    summary = result["summary"]
    lines = [f"# Generalization audit: {result['name']}", "",
             f"- candidate: `{result['candidate']}`; control: `{result['control']}`",
             f"- **verdict: {result['verdict']}** ({result['reason']})",
             f"- pre-registered rule: {result['rule_text']}",
             f"- CIs: board-clustered bootstrap, {result['bootstrap']['draws']} draws, seed "
             f"{result['bootstrap']['seed']}; luck adjustment {'on' if result['luck'] else 'off'}", ""]
    header = ["cell", "axis", "games", "boards", "win diff [95% CI]", "luck-adj win diff", "final VP diff",
              "dev overlap", f"status ({metric})"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for c in result["cells"]:
        adj = c["win_adj"]
        overlap = c["overlap_with_dev"]
        lines.append("| " + " | ".join([
            c["name"], c["axis"], str(c["games"]), str(c["boards"]),
            f"{_pp(c['win_raw']['diff'], 'win')} {_ci(c['win_raw']['ci'], 'win')}",
            f"{_pp(adj['diff'], 'win')} {_ci(adj['ci'], 'win')}" if adj else "n/a",
            f"{_pp(c['vp_raw']['diff'], 'vp')} {_ci(c['vp_raw']['ci'], 'vp')}",
            f"{overlap['shared_boards']}/{overlap['boards']}", c["status"]]) + " |")
    shrink = summary["shrinkage"]
    shrink_text = ("n/a" if shrink["point"] is None else f"{shrink['point']:.2f}") + \
        (f" [{shrink['ci'][0]:.2f}, {shrink['ci'][1]:.2f}]" if shrink.get("ci") else "") + \
        (f" ({shrink['note']})" if shrink.get("note") else "")
    worst = summary["worst"]
    lines += ["", f"- holdout shrinkage (holdout / dev effect, {metric}): {shrink_text}"]
    if shrink.get("warning"):
        lines.append(f"- WARNING: {shrink['warning']}")
    lines += [f"- gain holds (CI lower > 0): {', '.join(summary['holds']) or 'none'}",
              f"- null (CI covers 0): {', '.join(summary['null']) or 'none'}",
              f"- significantly negative (CI upper < 0): {', '.join(summary['negative']) or 'none'}",
              f"- worst cell: {worst['name']} ({worst['axis']}) {_pp(worst['diff'], metric)} {_ci(worst['ci'], metric)}"]
    errors = sum(c["luck_errors"] for c in result["cells"])
    if errors:
        lines.append(f"- luck replay errors: {errors} games left out of the luck-adjusted fit only "
                     "(raw differences use every game)")
    return "\n".join(lines) + "\n"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def write_generalization(result: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    experiments._write_json(output / "generalization.json", _jsonable(result))
    (output / "generalization.md").write_text(format_generalization(result))


# ---------------------------------------------------------------------------
# Audit spec templates
# ---------------------------------------------------------------------------

def _player_counts(scenario: str) -> tuple[int, ...]:
    return next((tuple(item["player_counts"]) for item in SCENARIO_METADATA if item["id"] == scenario),
                (3, 4, 5, 6))


def older_opponent(rules: dict[str, Any]) -> str:
    """An older Builder variant for the mode: classic base Builder, the pre-room expansion Builder for
    C&K, the marginal-route Seafarers Builder (pre fog-explore) for Seafarers."""
    if rules["scenario"] == "base":
        return "catan_engine.expansion_builder:ExpansionBuilder" if rules.get("cities_knights") else "builder"
    return "catan_engine.expansion_builder:seafarers_marginal"


def used_holdout_seeds(*, specs_dir: Path | None = None, ledger: Path | None = None,
                       extra: list[Path] | None = None) -> set[int]:
    seeds = {e["seed"] for e in collect(specs_dir=specs_dir, index=None, ledger=ledger) if is_holdout_seed(e["seed"])}
    for path in extra or []:
        for spec_path in path.rglob("*.json") if path.is_dir() else []:
            try:
                seed = json.loads(spec_path.read_text())["boards"]["seed"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if is_holdout_seed(seed):
                seeds.add(seed)
    return seeds


def _with_players(lineup: list[str], candidate: str, baseline: str, players: int) -> list[str]:
    arm = max(1, min(players - 1, players * lineup.count(candidate) // len(lineup)))
    return [candidate] * arm + [baseline] * (players - arm)


def audit_specs(spec: dict[str, Any], *, candidate: str, baseline: str | None = None, boards: int | None = None,
                opponents: list[str] | None = None, players: list[int] | None = None,
                maps: list[str] | None = None, used_seeds: set[int] | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Holdout variants of a candidate's dev/official spec: (axis, spec) pairs, every one on fresh reserved
    holdout boards. Opponent variants keep candidate and baseline at the table and fill the other seats with
    the opponent, so arm - control stays "candidate vs baseline" against a different field."""
    lineup = spec["lineup"]
    if candidate not in lineup:
        raise ValueError(f"candidate {candidate!r} is not in the lineup {lineup}")
    others = sorted(set(lineup) - {candidate})
    if baseline is None:
        if len(others) != 1:
            raise ValueError(f"give --baseline: the lineup has {len(others)} other policies {others}")
        baseline = others[0]
    if baseline not in others:
        raise ValueError(f"baseline {baseline!r} must be another lineup entry than the candidate: {others}")
    rules = dict(spec["rules"])
    scenario, n = rules["scenario"], rules["players"]
    count = boards or spec["boards"]["count"]
    used = set(used_seeds or set())

    def seed() -> int:
        value = max([HOLDOUT_SEED_MIN - 1, *used]) + 1
        used.add(value)
        return value

    def variant(suffix: str, axis: str, question: str, *, lineup_: list[str], rules_: dict[str, Any] | None = None,
                mode: str | None = None) -> tuple[str, dict[str, Any]]:
        r = rules_ or rules
        out = {key: value for key, value in spec.items() if key not in ("name", "question", "boards", "purpose",
                                                                         "candidate", "lineup", "rules")}
        # Same map: keep the dev spec's board mode; another map: random boards where the map has them.
        board_mode = mode or (_mode(spec) if r["scenario"] == scenario else
                              "random" if supports_random_board(r["scenario"], r["players"]) else "scenario")
        if board_mode == "random" and not supports_random_board(r["scenario"], r["players"]):
            board_mode = "scenario"
        return axis, {"name": f"{spec['name']}-audit-{suffix}", "question": question,
                      "primary_metric": spec.get("primary_metric", "win_rate_excess"), "purpose": "holdout",
                      "candidate": candidate, "rules": r,
                      "boards": {"mode": board_mode, "count": count, "seed": seed()},
                      "lineup": lineup_, **out}

    short = candidate.split(":")[-1]
    out = [variant("holdout", "holdout_boards",
                   f"Overfitting audit of {short}: does its gain over {baseline.split(':')[-1]} in "
                   f"{spec['name']} hold on fresh holdout boards (same setting)?", lineup_=list(lineup))]
    for opponent in opponents if opponents is not None else [MCTS, older_opponent(rules)]:
        if opponent in (candidate, baseline):
            continue
        fill = [candidate, baseline] + [opponent] * (n - 2)
        out.append(variant(f"vs-{opponent.split(':')[-1].lower()}", f"opponent:{opponent.split(':')[-1]}",
                           f"Overfitting audit of {short}: candidate vs {baseline.split(':')[-1]} at a table "
                           f"filled with {opponent.split(':')[-1]} (fresh holdout boards).", lineup_=fill))
    counts = players if players is not None else [p for p in ((4,) if n == 3 else (3,)) if p in _player_counts(scenario)]
    for p in counts:
        if p == n or p not in _player_counts(scenario):
            continue
        out.append(variant(f"{p}p", f"players:{p}",
                           f"Overfitting audit of {short}: the same comparison at {p} players (fresh holdout boards).",
                           lineup_=_with_players(lineup, candidate, baseline, p), rules_={**rules, "players": p}))
    if scenario != "base":
        for other in maps if maps is not None else [m for m in SEAFARERS_MAPS if m != scenario]:
            if other == scenario or n not in _player_counts(other):
                continue
            out.append(variant(other, f"map:{other}",
                               f"Overfitting audit of {short}: the same comparison on {other} (fresh holdout boards).",
                               lineup_=list(lineup), rules_={**rules, "scenario": other}))
    return out


def generalization_template(spec: dict[str, Any], variants: list[tuple[str, dict[str, Any]]], *, candidate: str,
                            baseline: str, dev_run: str | None = None) -> dict[str, Any]:
    """A ``generalization`` config for the emitted specs, pointing at their default run directories."""
    home = experiments.home()
    rel = lambda name: _rel(home / name)
    cells = [{"name": "dev", "axis": "dev", "runs": [dev_run or rel(spec["name"])]}]
    cells += [{"name": axis.replace(":", "-"), "axis": axis, "runs": [rel(v["name"])]} for axis, v in variants]
    return {"name": f"{spec['name']}-audit", "candidate": candidate, "control": baseline, "luck": True,
            "cells": cells}


def write_audit_specs(spec_path: Path, *, candidate: str, baseline: str | None = None, boards: int | None = None,
                      out_dir: Path | None = None, opponents: list[str] | None = None,
                      players: list[int] | None = None, maps: list[str] | None = None,
                      dev_run: str | None = None) -> list[Path]:
    spec = experiments.load_spec(spec_path)
    out_dir = out_dir or SPECS_DIR / "audit" / spec["name"]
    used = used_holdout_seeds(extra=[out_dir])
    variants = audit_specs(spec, candidate=candidate, baseline=baseline, boards=boards, opponents=opponents,
                           players=players, maps=maps, used_seeds=used)
    others = sorted(set(spec["lineup"]) - {candidate})
    baseline = baseline or others[0]
    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    for axis, variant in variants:
        errors = experiments.validate(variant)
        if errors:
            problems.append(f"{variant['name']} ({axis}): " + "; ".join(errors))
            continue
        path = out_dir / f"{variant['name']}.json"
        if path.exists():
            raise ValueError(f"{path} exists: audit specs are written once (delete it to regenerate)")
        path.write_text(json.dumps(variant, indent=2) + "\n")
        written.append(path)
    config = generalization_template(spec, [(a, v) for a, v in variants
                                            if (out_dir / f"{v['name']}.json") in written],
                                     candidate=candidate, baseline=baseline, dev_run=dev_run)
    config_path = out_dir / "generalization.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        written.append(config_path)
    for problem in problems:
        print(f"skipped {problem}")
    return written
