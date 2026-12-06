"""Standard bot experiments: one spec, varied boards, resumable runs and one report.

``run SPEC`` validates and resolves a JSON spec (docs/EXPERIMENTS.md), expands
it into tasks ``(board_index, dice_index, rotation)`` and plays each one with
``headless.play_game`` (verified box score included) in worker processes that
always use ``PYTHONHASHSEED=0``. Rows go to ``games.jsonl.gz`` in the output
directory as they finish; rerunning the same spec resumes, a changed spec is
refused. ``report DIR`` rebuilds ``report.json`` and ``report.md`` from the
stored rows only, so the same games always give the same report (decision
timing aside). ``verify DIR`` re-replays every stored game and checks its box
score.

Command line: ``python -m catan_engine.experiments run SPEC [--output DIR]
[--workers N]``, ``report DIR``, ``verify DIR [--workers N]`` and
``compare-spread DIR_A DIR_B [--json FILE]`` (paired competitiveness).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import datetime
import gzip
import hashlib
import itertools
import importlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Any, Callable, Iterator

from . import fingerprints, game_stats, headless
from .benchmark import source_fingerprints
from .seafarers import SeafarersGame
from .seafarers_maps import NATIVE_UNSUPPORTED_SCENARIOS, SCENARIO_METADATA, board_algorithm, supports_random_board

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
HOME_ENV, INDEX_ENV = "CATAN_EXPERIMENTS_DIR", "CATAN_EXPERIMENTS_INDEX"
SPEC_KEYS = {"name", "question", "primary_metric", "rules", "boards", "dice_per_board", "lineup", "seating",
             "window_offsets", "backend", "workers", "record", "artifacts", "purpose", "candidate", "analysis"}
# Optional keys: part of the resolved spec (and identity) only when given, so older specs keep their identity.
OPTIONAL_KEYS = ("purpose", "candidate")
# Optional post-run analyses: not part of the identity (they never change a game), off unless present.
ANALYSIS_KEYS = {"compression", "measure", "dynamics"}
COMPRESSION_KEYS = {"max_games", "rows_per_game", "boots", "sets", "seed"}
MEASURE_KEYS = {"treatment_point", "policy", "covariates", "metrics", "effects", "draws", "seed", "by_point"}
DYNAMICS_KEYS = {"candidate", "reference", "draws", "seed"}
RULE_KEYS = {"scenario", "players", "cities_knights", "target_vp", "domestic_trade", "turn_rule", "max_steps",
             "isolated_dice_rng"}
BOARD_KEYS = {"mode", "count", "seed"}
RECORD_KEYS = {"replays", "decision_timing"}
SEATINGS = ("all_rotations", "fixed", "cyclic_windows", "balanced_subsets")
POOL_SEATINGS = ("cyclic_windows", "balanced_subsets")  # a pool of policies larger than the table
PRIMARY_METRICS = ("win_rate_excess", "win_rate", "mean_vp")
# Live measurements: reported, never compared (worker count, load and order change them).
TIMING_FIELDS = ("seconds", "stats_seconds", "timing")
# Which ``run`` invocation played a row: provenance, different in every directory, never compared.
VOLATILE_FIELDS = TIMING_FIELDS + ("invocation",)
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261006
MODELS = Path(__file__).with_name("models")
# Bump when run_task's rows change meaning: it is part of the identity, while
# experiments.py itself is not (report-only edits must not block a resume).
ROW_SCHEMA = 1
STDLIB = tuple(str(Path(sysconfig.get_paths()[key]).resolve()) for key in ("stdlib", "platstdlib"))
# Tooling around games, never inside a policy's decision: left out of policy hashes.
ORCHESTRATION = frozenset({"__main__", "catan_engine.experiments", "catan_engine.fingerprints",
                           "catan_engine.overfit", "catan_engine.dynamics"})
# Per process, re-used only while every probed file is unchanged: key -> probe.
_PROBES: dict[tuple, dict[str, Any]] = {}


class SpecError(ValueError):
    """The spec cannot run; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]):
        super().__init__("invalid experiment spec:\n  " + "\n  ".join(errors))
        self.errors = errors


class ExperimentError(RuntimeError):
    """The output directory cannot take this run (a different experiment, unreadable files)."""


# ---------- spec: validation and resolution ----------

def _is_int(value: Any) -> bool:
    return type(value) is int


def validate(spec: Any) -> list[str]:
    """Every problem with ``spec``; empty when it can run. Checked before any game is played."""
    if not isinstance(spec, dict):
        return ["the spec must be a JSON object"]
    errors = [f"unknown key {key!r}" for key in sorted(set(spec) - SPEC_KEYS)]
    name = spec.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        errors.append("name must be a non-empty string of letters, digits, '.', '_' or '-' (it names the directory)")
    for key in ("question",):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            errors.append(f"{key} must be a non-empty string, recorded before the first game")
    if spec.get("primary_metric") not in PRIMARY_METRICS:
        errors.append(f"primary_metric must be one of {', '.join(PRIMARY_METRICS)}")
    rules = spec.get("rules")
    scenario, players = None, None
    if not isinstance(rules, dict):
        errors.append("rules must be an object")
    else:
        errors += [f"unknown rules key {key!r}" for key in sorted(set(rules) - RULE_KEYS)]
        scenario, players = rules.get("scenario"), rules.get("players")
        if scenario not in headless.SCENARIOS:
            errors.append(f"rules.scenario must be one of {', '.join(headless.SCENARIOS)}")
        counts = next((item["player_counts"] for item in SCENARIO_METADATA if item["id"] == scenario), (3, 4, 5, 6))
        if not _is_int(players) or players not in counts:
            errors.append(f"rules.players must be one of {', '.join(map(str, counts))} for this scenario")
            players = None
        for key in ("cities_knights", "domestic_trade", "isolated_dice_rng"):
            if key in rules and type(rules[key]) is not bool:
                errors.append(f"rules.{key} must be true or false")
        target = rules.get("target_vp")
        if target is not None and (not _is_int(target) or not 5 <= target <= 30):
            errors.append("rules.target_vp must be null (scenario standard) or an integer from 5 to 30")
        turn_rule = rules.get("turn_rule", "paired")
        if turn_rule not in ("paired", "classic") or (turn_rule == "classic" and players is not None and players < 5):
            errors.append("rules.turn_rule must be paired, or classic for 5-6 players")
        if "max_steps" in rules and (not _is_int(rules["max_steps"]) or rules["max_steps"] < 1):
            errors.append("rules.max_steps must be a positive integer")
    boards = spec.get("boards")
    if not isinstance(boards, dict):
        errors.append("boards must be an object with count and seed (and optionally mode)")
    else:
        errors += [f"unknown boards key {key!r}" for key in sorted(set(boards) - BOARD_KEYS)]
        mode = boards.get("mode", "random" if scenario == "base" else "scenario")
        if mode not in ("random", "scenario"):
            errors.append("boards.mode must be random or scenario")
        elif (mode == "random" and isinstance(scenario, str) and _is_int(players)
              and not supports_random_board(scenario, players)):
            errors.append("boards.mode random is available for base and the Seafarers maps "
                          "(not greater-catan); use mode scenario")
        if not _is_int(boards.get("count")) or boards["count"] < 1:
            errors.append("boards.count must be a positive integer")
        if not _is_int(boards.get("seed")):
            errors.append("boards.seed must be an integer")
    if "dice_per_board" in spec and (not _is_int(spec["dice_per_board"]) or spec["dice_per_board"] < 1):
        errors.append("dice_per_board must be a positive integer")
    lineup = spec.get("lineup")
    if not isinstance(lineup, list) or not lineup or not all(isinstance(n, str) and n for n in lineup):
        errors.append("lineup must be a list of policy names, one per seat")
    else:
        if spec.get("seating") in POOL_SEATINGS:
            # cyclic_windows: a pool of N >= players distinct policies; game r seats pool[(r + k) % N] in seat k.
            # balanced_subsets: board b plays one players-subset of the pool in all its seat rotations, the
            # subsets and their cyclic orders cycling over boards (balanced_table).
            name = spec["seating"]
            if players is not None and len(lineup) < players:
                errors.append(f"{name} needs at least {players} policies in the lineup pool")
            if len(set(lineup)) != len(lineup):
                errors.append(f"{name} needs distinct policies in the lineup pool")
            offsets = spec.get("window_offsets")
            if "window_offsets" in spec and not (
                    isinstance(offsets, list) and all(_is_int(o) and 0 <= o < len(lineup) for o in offsets)
                    and len(set(offsets)) == len(offsets) == players and offsets[0] == 0):
                errors.append(f"window_offsets must be {players} distinct integers in [0, {len(lineup)}), "
                              "starting with 0")
        elif players is not None and len(lineup) != players:
            errors.append(f"lineup has {len(lineup)} policies for {players} players (one per seat)")
        for policy in sorted(set(lineup)):
            try:
                headless.resolve_policy(policy)
            except ValueError as error:
                errors.append(str(error))
    if spec.get("seating", "all_rotations") not in SEATINGS:
        errors.append("seating must be all_rotations, fixed, cyclic_windows or balanced_subsets")
    if "window_offsets" in spec and spec.get("seating") != "cyclic_windows":
        errors.append("window_offsets needs seating cyclic_windows")
    if spec.get("backend", "python") not in ("python", "rust"):
        errors.append("backend must be python or rust")
    elif spec.get("backend") == "rust":
        if isinstance(rules, dict) and rules.get("isolated_dice_rng"):
            errors.append("rules.isolated_dice_rng needs backend python")
        if scenario in NATIVE_UNSUPPORTED_SCENARIOS:
            errors.append(f"backend rust does not implement {scenario}; use backend python")
        try:
            from ._catan_native import NativeGame  # noqa: F401
        except ImportError:
            errors.append("backend rust needs the native module: python scripts/build_native.py")
    workers = spec.get("workers")
    if workers is not None and (not _is_int(workers) or workers < 1):
        errors.append("workers must be null (all cores) or a positive integer")
    record = spec.get("record", {})
    if not isinstance(record, dict):
        errors.append("record must be an object")
    else:
        errors += [f"unknown record key {key!r}" for key in sorted(set(record) - RECORD_KEYS)]
        errors += [f"record.{key} must be true or false" for key in RECORD_KEYS
                   if key in record and type(record[key]) is not bool]
    errors += _analysis_errors(spec.get("analysis"))
    analysis = spec.get("analysis") if isinstance(spec.get("analysis"), dict) else {}
    for key in ("compression", "measure"):
        if analysis.get(key) not in (None, False) and isinstance(record, dict) and record.get("replays") is False:
            errors.append(f"analysis.{key} needs record.replays (it re-walks the stored replays)")
    artifacts = spec.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(isinstance(path, str) for path in artifacts):
        errors.append("artifacts must be a list of file paths")
    else:
        errors += [f"artifact {path!r} is not a file" for path in artifacts if not _artifact_path(path).is_file()]
    from . import overfit  # reserved holdout boards (docs/EXPERIMENTS.md, "Overfitting audit")
    errors += overfit.validate_purpose(spec)
    return errors


def _artifact_path(path: str) -> Path:
    """Relative artifact paths are relative to the repository root."""
    return Path(path) if Path(path).is_absolute() else ROOT / path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PROBE_DECISIONS, PROBE_CAP = 40, 200  # decisions after setup, and in all, of the probe game


def _policy_environment() -> dict[str, str]:
    """``CATAN_*`` variables, which select checkpoints and options; the experiments' own are excluded."""
    return {key: value for key, value in sorted(os.environ.items())
            if key.startswith("CATAN_") and key not in (HOME_ENV, INDEX_ENV)}


def _installed(path: Path) -> bool:
    return bool({"site-packages", "dist-packages"} & set(path.parts))


def _outside_python(path: Path) -> bool:
    """Not part of the interpreter, its standard library or installed packages."""
    return not str(path).startswith(STDLIB) and not _installed(path)


# Pseudo filesystems and scratch space: what is read there changes between runs, never a policy's version.
VOLATILE_ROOTS = ("/proc/", "/sys/", "/dev/", "/run/", "/var/run/", "/tmp/", "/var/tmp/")


def _volatile(path: Path) -> bool:
    text = str(path)
    if path.is_relative_to(ROOT):  # a checkout may itself live in a temp dir (scratch exports, CI)
        return False
    return text.startswith(VOLATILE_ROOTS) or text.startswith(str(Path(tempfile.gettempdir()).resolve()) + os.sep)


def _portable(path: Path) -> str:
    """A path key that does not depend on where this checkout lives: repo-relative, else ``~/...``."""
    path = Path(path)
    if path.is_relative_to(ROOT):
        return str(path.relative_to(ROOT))
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)


def _portable_environment(environment: dict[str, str]) -> dict[str, str]:
    """``CATAN_*`` values that are paths get the same portable form as files."""
    return {key: _portable(Path(value).resolve()) if value.startswith(("/", "~")) else value
            for key, value in environment.items()}


def _opened_for_reading(args: tuple) -> bool:
    """An audit ``open`` event (path, mode, flags) that only reads a path."""
    if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return False
    mode = args[1] if len(args) > 1 else None
    if isinstance(mode, str):
        return not any(flag in mode for flag in "wax+")
    flags = args[2] if len(args) > 2 and isinstance(args[2], int) else os.O_RDONLY
    return flags & os.O_ACCMODE == os.O_RDONLY  # os.open passes flags, not a mode string


def _distributions(paths: list[Path]) -> dict[str, str]:
    """Installed distributions (name -> version) owning these files: versions, not bytes, identify them."""
    owners = importlib.metadata.packages_distributions()
    result = {}
    for path in paths:
        parts = path.parts
        index = max(i for i, part in enumerate(parts) if part in ("site-packages", "dist-packages"))
        top = parts[index + 1].removesuffix(".py").split(".")[0] if index + 1 < len(parts) else ""
        for name in owners.get(top, [top]):
            try:
                result[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                result[name] = "unknown"
    return dict(sorted(result.items()))


def probe_policy(name: str, game: dict[str, Any], baseline: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Worker entry point, one fresh process per policy: play a short game with it, hash what it used.

    The policy takes every seat for setup and up to ``PROBE_DECISIONS``
    decisions of the main game (``PROBE_CAP`` in all), so code it imports
    lazily (e.g. a native simulator first used after setup) loads. Returns
    the sha256 of every loaded module outside the standard library and
    installed packages (engine, policy code, native extension modules), except
    the orchestration modules (``ORCHESTRATION``) and the interpreter's startup
    modules (``baseline``); the name and version of every installed
    distribution it loaded; every other file it opened only for reading
    outside the interpreter, packages and volatile places (``/proc``, ``/sys``,
    temp dirs), keyed by a portable path; and the ``CATAN_*`` environment.
    External policies (``jev``) are only imported: a decision would be a paid request.
    """
    opened: set[str] = set()

    def audit(event: str, args: tuple) -> None:
        if event == "open" and _opened_for_reading(args):
            opened.add(os.fsdecode(args[0]))
    sys.addaudithook(audit)
    factory = headless.resolve_policy(name)
    problem, after_setup = None, 0
    if name not in headless.EXTERNAL_POLICIES:
        try:
            env = headless.make_env(game["scenario"], game["players"], cities_knights=game["cities_knights"],
                                    backend=game["backend"], max_steps=PROBE_CAP)
            observation = env.reset(seed=0)
            agents = [factory(seat) for seat in range(game["players"])]
            while env.actor is not None and after_setup < PROBE_DECISIONS:
                after_setup += not env.game.phase.startswith("setup")
                observation = env.step(env.actor, agents[env.actor].choose_action(observation))["observation"]
        except Exception as error:  # still hash what loaded; the games will report the failure
            problem = f"{type(error).__name__}: {str(error)[:200]}"
    modules, paths, installed = {}, {}, []
    for module_name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if module_name in baseline or module_name in ORCHESTRATION or not path:
            continue
        resolved = Path(path).resolve()
        if not resolved.is_file() or str(resolved).startswith(STDLIB) and not _installed(resolved):
            continue
        if _installed(resolved):
            installed.append(resolved)
        else:
            modules[module_name], paths[module_name] = _sha256(resolved), str(resolved)
    files, file_paths = {}, {}
    for text in sorted(opened):
        resolved = Path(text).resolve()
        if (resolved.is_file() and _outside_python(resolved) and not _volatile(resolved)
                and resolved.suffix not in (".py", ".pyc") and str(resolved) not in paths.values()):
            files[_portable(resolved)], file_paths[_portable(resolved)] = _sha256(resolved), str(resolved)
    return {"name": name, "modules": modules, "paths": paths, "distributions": _distributions(installed),
            "files_read": files, "files_read_paths": file_paths,
            "environment": _portable_environment(_policy_environment()), "decisions_after_setup": after_setup,
            "probe_error": problem}


_PROBE_SCRIPT = (
    "import sys\n"
    "baseline = frozenset(sys.modules)\n"
    "import json\n"
    "from catan_engine.experiments import probe_policy\n"
    "print(json.dumps(probe_policy(sys.argv[1], json.loads(sys.argv[2]), baseline)))\n")


def _probe_processes(names: list[str], game: dict[str, Any]) -> list[dict[str, Any]]:
    """One clean interpreter per policy (not a multiprocessing child, which re-imports the caller's
    ``__main__``), so the loaded set is the policy's own and the same from the CLI, a script or pytest."""
    env = {**os.environ, "PYTHONHASHSEED": "0",
           "PYTHONPATH": os.pathsep.join([str(Path.cwd()), *(p for p in sys.path if p)])}
    processes = [(name, subprocess.Popen([sys.executable, "-c", _PROBE_SCRIPT, name, json.dumps(game)],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env))
                 for name in names]
    probes = []
    for name, process in processes:
        out, err = process.communicate()
        if process.returncode:
            raise SpecError([f"policy {name!r} could not be probed: {(err.strip().splitlines() or ['?'])[-1]}"])
        probes.append(json.loads(out.strip().splitlines()[-1]))
    return probes


def _probe_current(probe: dict[str, Any]) -> bool:
    """Every file a cached probe hashed is unchanged (a changed import line changes its file too),
    and so is the ``CATAN_*`` environment."""
    try:
        return (probe["environment"] == _portable_environment(_policy_environment())
                and all(_sha256(Path(probe["paths"][name])) == digest for name, digest in probe["modules"].items())
                and all(_sha256(Path(probe["files_read_paths"][key])) == digest
                        for key, digest in probe["files_read"].items())
                and all(importlib.metadata.version(name) == version for name, version in probe["distributions"].items()
                        if version != "unknown"))
    except importlib.metadata.PackageNotFoundError:
        return False
    except OSError:
        return False


def _tree_sha256(directory: Path) -> str:
    files = sorted(path for path in directory.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    entries = [[str(path.relative_to(directory)), _sha256(path)] for path in files]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def policy_hashes(names: list[str], game: dict[str, Any], artifacts: list[dict[str, str]]) -> dict[str, Any]:
    """Per policy: a hash of its loaded code, files read, ``CATAN_*`` environment, its (empty) factory
    config, the artifacts and ``models/``.

    ``policy_hash`` (12 hex) is what rows and report labels carry (``name@hash``).
    """
    key = lambda name: (name, game["backend"], game["scenario"], game["players"], game["cities_knights"])
    missing = sorted({name for name in names if key(name) not in _PROBES or not _probe_current(_PROBES[key(name)])})
    for probe in _probe_processes(missing, game):
        _PROBES[key(probe["name"])] = probe
    models = _tree_sha256(MODELS) if MODELS.is_dir() else None
    result = {}
    for name in sorted(set(names)):
        probe = _PROBES[key(name)]
        payload = {"policy": name, "config": {}, "modules": probe["modules"], "files_read": probe["files_read"],
                   "environment": probe["environment"], "distributions": probe["distributions"],
                   "artifacts": [artifact["sha256"] for artifact in artifacts], "models": models}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        result[name] = {"policy_hash": digest[:12], "sha256": digest, "config": {}, "models_sha256": models,
                        "modules": probe["modules"], "distributions": probe["distributions"],
                        "files_read": probe["files_read"], "files_read_paths": probe["files_read_paths"],
                        "environment": probe["environment"],
                        **({"probe_error": probe["probe_error"]} if probe["probe_error"] else {})}
    return result


def _engine(backend: str) -> dict[str, Any]:
    if backend == "python":
        return {"backend": "python", "version": "python-engine"}
    from . import _catan_native
    from .rust_backend import ENGINE
    return {"backend": "rust", "version": ENGINE, "native_module_sha256": _sha256(Path(_catan_native.__file__))}


def _code_fingerprints(backend: str) -> dict[str, str]:
    """The code that plays and analyzes games (experiments.py is covered by ROW_SCHEMA instead)."""
    fingerprints = source_fingerprints(backend=backend)
    for module in (headless, game_stats):
        fingerprints[Path(module.__file__).name] = _sha256(Path(module.__file__))
    return dict(sorted(fingerprints.items()))


def _analysis_errors(analysis: Any) -> list[str]:
    """Problems with the optional ``analysis`` block (``{"compression": {...}}``)."""
    if analysis is None:
        return []
    if not isinstance(analysis, dict):
        return ["analysis must be an object, e.g. {\"compression\": {}}"]
    errors = [f"unknown analysis key {key!r}" for key in sorted(set(analysis) - ANALYSIS_KEYS)]
    errors += _measure_errors(analysis.get("measure"))
    errors += _dynamics_errors(analysis.get("dynamics"))
    options = analysis.get("compression")
    if options is None or options is False:
        return errors
    if options is True:
        options = {}
    if not isinstance(options, dict):
        return errors + ["analysis.compression must be an object of options (or true)"]
    errors += [f"unknown analysis.compression key {key!r}" for key in sorted(set(options) - COMPRESSION_KEYS)]
    for key in ("max_games", "rows_per_game", "boots"):
        if key in options and options[key] is not None and (not _is_int(options[key]) or options[key] < 1):
            errors.append(f"analysis.compression.{key} must be a positive integer")
    if "seed" in options and not _is_int(options["seed"]):
        errors.append("analysis.compression.seed must be an integer")
    sets = options.get("sets")
    if sets is not None and (not isinstance(sets, list) or not set(sets) <= {"b56", "pooled", "flat"} or not sets):
        errors.append("analysis.compression.sets must be a non-empty list of b56, pooled, flat")
    return errors


def _measure_errors(options: Any) -> list[str]:
    """Problems with ``analysis.measure`` (``{"treatment_point": ..., ...}``); leakage is refused here too."""
    if options is None or options is False:
        return []
    if not isinstance(options, dict):
        return ["analysis.measure must be an object with a treatment_point, e.g. {\"treatment_point\": \"setup\"}"]
    errors = [f"unknown analysis.measure key {key!r}" for key in sorted(set(options) - MEASURE_KEYS)]
    if "treatment_point" not in options:
        return errors + ["analysis.measure.treatment_point is required (board, setup, play or turn:N)"]
    from .measure import points  # pure Python, no numpy: never part of a policy hash
    covariates = options.get("covariates", "auto")
    if not (isinstance(covariates, str) or (isinstance(covariates, list)
                                            and all(isinstance(c, str) for c in covariates))):
        return errors + ["analysis.measure.covariates must be auto, none, a comma list or a list of names"]
    try:
        point = points.parse_point(options["treatment_point"])
        points.resolve(point, options.get("covariates", "auto"))
    except ValueError as error:
        errors.append(f"analysis.measure: {error}")
    metrics = options.get("metrics")
    if metrics is not None and (not isinstance(metrics, list) or not metrics or not set(metrics) <= {"win", "vp"}):
        errors.append("analysis.measure.metrics must be a non-empty list of win, vp")
    effects = options.get("effects")
    if effects is not None and (not isinstance(effects, list) or not all(
            isinstance(e, (int, float)) and not isinstance(e, bool) and e != 0 for e in effects)):
        errors.append("analysis.measure.effects must be a list of non-zero numbers")
    for key in ("draws",):
        if key in options and (not _is_int(options[key]) or options[key] < 1):
            errors.append(f"analysis.measure.{key} must be a positive integer")
    if "seed" in options and not _is_int(options["seed"]):
        errors.append("analysis.measure.seed must be an integer")
    if "by_point" in options and type(options["by_point"]) is not bool:
        errors.append("analysis.measure.by_point must be true or false")
    if "policy" in options and not isinstance(options["policy"], str):
        errors.append("analysis.measure.policy must be a lineup policy name")
    return errors


def _dynamics_errors(options: Any) -> list[str]:
    """Problems with ``analysis.dynamics`` (``true`` or ``{"candidate": ..., "draws": ...}``)."""
    if options is None or options is False or options is True:
        return []
    if not isinstance(options, dict):
        return ["analysis.dynamics must be true, false or an object of options"]
    errors = [f"unknown analysis.dynamics key {key!r}" for key in sorted(set(options) - DYNAMICS_KEYS)]
    for key in ("candidate", "reference"):
        if key in options and (not isinstance(options[key], str) or not options[key].strip()):
            errors.append(f"analysis.dynamics.{key} must be a non-empty policy name")
    if "draws" in options and (not _is_int(options["draws"]) or options["draws"] < 1):
        errors.append("analysis.dynamics.draws must be a positive integer")
    if "seed" in options and not _is_int(options["seed"]):
        errors.append("analysis.dynamics.seed must be an integer")
    return errors


def run_analyses(spec: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Run the spec's optional analyses on a finished directory (lazy import: never part of a policy hash)."""
    analyses: dict[str, Any] = {}
    options = (spec.get("analysis") or {}).get("compression")
    if options not in (None, False):
        from .compression import analyze
        try:
            analyses["compression"] = analyze(directory, **({} if options is True else options))
        except Exception as error:  # noqa: BLE001 - the games and report are already stored; say so, do not fail
            print(f"[analysis] compression failed: {type(error).__name__}: {error}", file=sys.stderr)
            analyses["compression"] = {"error": f"{type(error).__name__}: {error}"}
    options = (spec.get("analysis") or {}).get("measure")
    if options not in (None, False):
        from .measure import estimate
        kwargs = {k: v for k, v in options.items() if k != "effects" and k != "metrics"}
        try:   # writes MEASURE.md + measure.json into the directory
            analyses["measure"] = estimate(directory, metrics=tuple(options.get("metrics", ["win"])),
                                           effects=tuple(options.get("effects") or ()), **kwargs)
        except Exception as error:  # noqa: BLE001
            print(f"[analysis] measure failed: {type(error).__name__}: {error}", file=sys.stderr)
            analyses["measure"] = {"error": f"{type(error).__name__}: {error}"}
    options = (spec.get("analysis") or {}).get("dynamics")
    if options not in (None, False):
        from .dynamics import analyze_runs
        kwargs = {} if options is True else dict(options)
        try:  # writes DYNAMICS.md + dynamics.json into the directory
            analyses["dynamics"] = analyze_runs(directory, **kwargs)
        except Exception as error:  # noqa: BLE001
            print(f"[analysis] dynamics failed: {type(error).__name__}: {error}", file=sys.stderr)
            analyses["dynamics"] = {"error": f"{type(error).__name__}: {error}"}
    return analyses


def resolve(spec: dict[str, Any]) -> dict[str, Any]:
    """The explicit experiment: every rule and default written out, plus the code it runs.

    Raises ``SpecError`` for an invalid spec. The result's ``identity`` (sha256
    over everything but provenance and workers) decides whether a run may resume.
    """
    errors = validate(spec)
    if errors:
        raise SpecError(errors)
    rules = spec["rules"]
    scenario, players = rules["scenario"], rules["players"]
    cities_knights = rules.get("cities_knights", False)
    standard = SeafarersGame(scenario, players, seed=0, cities_knights=cities_knights).target_score
    backend = spec.get("backend", "python")
    record = spec.get("record", {})
    boards = spec["boards"]
    artifacts = [{"path": path, "sha256": _sha256(_artifact_path(path))} for path in spec.get("artifacts", [])]
    probe = {"backend": backend, "scenario": scenario, "players": players, "cities_knights": cities_knights}
    mode = boards.get("mode", "random" if scenario == "base" else "scenario")
    resolved = {
        "schema_version": SCHEMA_VERSION, "row_schema": ROW_SCHEMA, "name": spec["name"], "question": spec["question"],
        "primary_metric": spec["primary_metric"],
        "rules": {"scenario": scenario, "players": players, "cities_knights": cities_knights,
                  "target_vp": rules.get("target_vp") or standard,
                  "domestic_trade": rules.get("domestic_trade", True),
                  "turn_rule": rules.get("turn_rule", "paired"), "max_steps": rules.get("max_steps", 5000),
                  # common random numbers (dice on their own stream); written only when on, so every other
                  # spec's identity is unchanged
                  **({"isolated_dice_rng": True} if rules.get("isolated_dice_rng") else {})},
        "boards": {"mode": mode, "count": boards["count"], "seed": boards["seed"],
                   "algorithm": board_algorithm(scenario) if mode == "random" else None},
        "dice_per_board": spec.get("dice_per_board", 1),
        "lineup": list(spec["lineup"]),
        "seating": spec.get("seating", "all_rotations"),
        **({"window_offsets": list(spec["window_offsets"])} if "window_offsets" in spec else {}),
        "backend": backend,
        "record": {"replays": record.get("replays", True), "decision_timing": record.get("decision_timing", True)},
        "artifacts": artifacts,
        **{key: spec[key] for key in OPTIONAL_KEYS if key in spec},
        "seeds": {"derivation": "sha256('{boards.seed}|board|{i}') and sha256('{boards.seed}|dice|{i}|{j}'), "
                                "48 bits; a collision is an error",
                  "policy": "game seed * 1009 + seat (headless convention)", "pythonhashseed": "0"},
        "code": {"engine": _engine(backend), "source_fingerprints": _code_fingerprints(backend),
                 "policies": policy_hashes(spec["lineup"], probe, artifacts)},
    }
    resolved["tasks"] = len(expand(resolved))
    resolved["identity"] = identity(resolved)
    return resolved


def identity(resolved: dict[str, Any]) -> str:
    """sha256 over the experiment; provenance and behaviour fingerprints (derived, cached) are not part of it."""
    payload = {key: value for key, value in resolved.items()
               if key not in ("identity", "provenance", "workers", "behavior")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_spec(path: str | Path) -> dict[str, Any]:
    try:
        spec = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise SpecError([f"cannot read {path}: {error}"]) from None
    return spec


# ---------- tasks ----------

def _derive(base: int, label: str, used: set[int]) -> int:
    """A 48-bit seed from ``base`` and ``label`` alone, so adding tasks never moves another task's seed.

    Two labels drawing one seed would play an identical game twice; at 48 bits
    that is astronomically unlikely, and it is an error rather than a re-draw.
    """
    value = int(hashlib.sha256(f"{base}|{label}".encode()).hexdigest()[:12], 16)
    if value in used:
        raise SpecError([f"boards.seed {base} gives two tasks the same seed ({label}); choose another boards.seed"])
    used.add(value)
    return value


def expand(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    """Tasks in canonical order. A task's seeds depend only on the spec, never on workers or order."""
    lineup = resolved["lineup"]
    rotations, seen = [], set()
    if resolved["seating"] == "balanced_subsets":  # distinct pool: every rotation of a board's table is a game
        rotations = list(range(resolved["rules"]["players"]))
    for rotation in range(len(lineup) if resolved["seating"] in ("all_rotations", "cyclic_windows") else 0):
        seating = tuple(seats_for(resolved, rotation))
        if seating not in seen:  # all-same lineups: rotations would be identical games
            seen.add(seating)
            rotations.append(rotation)
    if resolved["seating"] == "fixed":
        rotations = [0]
    base, random_boards = resolved["boards"]["seed"], resolved["boards"]["mode"] == "random"
    board_seeds, game_seeds = set(), set()
    tasks = []
    for board in range(resolved["boards"]["count"]):
        board_seed = _derive(base, f"board|{board}", board_seeds) if random_boards else None
        for dice in range(resolved["dice_per_board"]):
            seed = _derive(base, f"dice|{board}|{dice}", game_seeds)
            for rotation in rotations:
                tasks.append({"task_id": f"b{board}-d{dice}-r{rotation}", "board_index": board, "dice_index": dice,
                              "rotation": rotation, "seed": seed, "board_seed": board_seed,
                              "seats": seats_for(resolved, rotation, board)})
    return tasks


def balanced_table(pool_size: int, players: int, board_index: int) -> list[int]:
    """Pool indices seated at board ``board_index`` under ``balanced_subsets``, in seat order for rotation 0.

    Boards cycle through all C(pool_size, players) subsets (lexicographic); the c-th pass over the subsets
    uses the c-th cyclic order of each subset (its first member fixed, the rest permuted:
    (players - 1)! orders). A board plays its table in all ``players`` cyclic rotations, so within a board
    every member sits in every seat once. Over any multiple of C(pool_size, players) boards every pool member
    sits in every seat equally often against every opponent subset; over C(pool_size, players) *
    (players - 1)! boards also against every cyclic arrangement of those opponents.
    """
    subsets = list(itertools.combinations(range(pool_size), players))
    orders = list(itertools.permutations(range(1, players)))
    subset = subsets[board_index % len(subsets)]
    order = orders[(board_index // len(subsets)) % len(orders)]
    return [subset[0]] + [subset[i] for i in order]


def seats_for(resolved: dict[str, Any], rotation: int, board_index: int = 0) -> list[str]:
    """The policy in each seat of a task. ``cyclic_windows``: seat k gets pool[(rotation + offset_k) % N] (offsets
    ``window_offsets``, default 0..players-1), so over the N rotations of a board every pool policy sits in every
    seat exactly once; otherwise headless's cyclic shift."""
    lineup = resolved["lineup"]
    if resolved["seating"] == "balanced_subsets":
        players = resolved["rules"]["players"]
        table = balanced_table(len(lineup), players, board_index)
        return [lineup[table[(rotation + k) % players]] for k in range(players)]
    if resolved["seating"] == "cyclic_windows":
        offsets = resolved.get("window_offsets") or range(resolved["rules"]["players"])
        return [lineup[(rotation + offset) % len(lineup)] for offset in offsets]
    return headless.seat_assignment(lineup, rotation)


def run_task(task: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    """Play one task (worker entry point): the headless row plus the task's coordinates."""
    rules = resolved["rules"]
    windows = resolved["seating"] in POOL_SEATINGS  # the task's seats are played as given, rotation 0
    row = headless.play_game(task["seed"], task["seats"] if windows else resolved["lineup"],
                             rotation=0 if windows else task["rotation"], scenario=rules["scenario"],
                             players=rules["players"], cities_knights=rules["cities_knights"],
                             target_score=rules["target_vp"], domestic_trade=rules["domestic_trade"],
                             max_steps=rules["max_steps"], turn_rule=rules["turn_rule"], backend=resolved["backend"],
                             board_seed=task["board_seed"], keep_replay=True,
                             timing=resolved["record"]["decision_timing"],
                             **({"isolated_dice_rng": True} if rules.get("isolated_dice_rng") else {}))
    row.setdefault("board_seed", None)
    if windows:
        row["rotation"] = task["rotation"]
    hashes = resolved["code"]["policies"]
    return {"task_id": task["task_id"], "board_index": task["board_index"], "dice_index": task["dice_index"],
            "policy_hashes": [hashes[name]["policy_hash"] for name in row["seats"]], **row}


@contextmanager
def _hash_seed_zero() -> Iterator[None]:
    """Spawned workers inherit PYTHONHASHSEED=0 (the Builder iterates string sets)."""
    previous = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = previous


def _parallel(function: Callable[..., Any], items: list[Any], workers: int, *args: Any,
              done: Callable[[Any], None]) -> None:
    """Run ``function(item, *args)`` in spawned processes (even for one worker) with hash seed 0."""
    if not items:
        return
    # Submit by importable name: under ``python -m`` this module is __main__.
    module = f"{__package__}.experiments" if function.__module__ == "__main__" else function.__module__
    worker = getattr(importlib.import_module(module), function.__name__)
    context = multiprocessing.get_context("spawn")
    with _hash_seed_zero(), ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=context) as pool:
        futures = [pool.submit(worker, item, *args) for item in items]
        try:
            for future in as_completed(futures):
                done(future.result())
        except BaseException:
            # Ctrl-C: stop queued and running games; finished rows are already on disk.
            processes = list((pool._processes or {}).values())
            pool.shutdown(wait=False, cancel_futures=True)
            for process in processes:
                process.terminate()
            raise


# ---------- the output directory ----------

def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _git() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None
    status = git("status", "--porcelain")
    source = git("status", "--porcelain", "--", "src")
    # Dirty runs are allowed, only marked: policy hashes identify the code that actually ran.
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status),
            "dirty_src": None if source is None else sorted(line[3:] for line in source.splitlines() if line)}


def _provenance(spec: dict[str, Any], spec_path: str | None) -> dict[str, Any]:
    return {"git": _git(), "python": platform.python_version(), "platform": platform.platform(),
            "cpus": os.cpu_count(), "spec_file": spec_path, "spec_as_given": spec, "runs": []}


def home() -> Path:
    """Default outputs, the run index and the fingerprint cache (``$CATAN_EXPERIMENTS_DIR`` overrides)."""
    return Path(os.environ.get(HOME_ENV) or ROOT / "work" / "experiments")


def default_output(name: str) -> Path:
    return home() / name


def index_path() -> Path:
    return Path(os.environ.get(INDEX_ENV) or home() / "index.jsonl")


def _spec_committed(spec_path: str | None) -> bool:
    """The spec file is tracked in this repository and unchanged."""
    if not spec_path:
        return False
    path = Path(spec_path).resolve()
    if not path.is_relative_to(ROOT):
        return False
    run_git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    try:
        tracked = run_git("ls-files", "--error-unmatch", str(path)).returncode == 0
        return tracked and not run_git("status", "--porcelain", "--", str(path)).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False


def _status(git: dict[str, Any], spec_path: str | None, spec: dict[str, Any] | None = None) -> tuple[str, str]:
    """``official`` needs a clean ``src/`` and a committed spec file whose content is the spec that ran;
    anything else is exploratory (never refused)."""
    reasons = []
    if git.get("dirty_src") is None:
        reasons.append("no git")
    elif git["dirty_src"]:
        reasons.append(f"{len(git['dirty_src'])} dirty path(s) under src/")
    if not _spec_committed(spec_path):
        reasons.append("spec file not committed")
    else:
        try:
            same = spec is None or json.loads(Path(spec_path).read_text()) == spec
        except (OSError, ValueError):
            same = False
        if not same:
            reasons.append("spec differs from the committed file")
    return ("exploratory", "; ".join(reasons)) if reasons else ("official", "clean src/ and committed spec")


def _read_rows(directory: Path) -> list[dict[str, Any]]:
    """Finished rows: the merged archive plus any rows a stopped run left in the partial file."""
    rows = []
    archive = directory / "games.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as stream:
            rows += [json.loads(line) for line in stream if line.strip()]
    partial = directory / "games.partial.jsonl"
    if partial.exists():
        for line in partial.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:  # a line cut short when the run was stopped
                continue
    unique = {row["task_id"]: row for row in rows}
    return list(unique.values())


def _task_order(tasks: list[dict[str, Any]]) -> dict[str, int]:
    return {task["task_id"]: index for index, task in enumerate(tasks)}


def _write_archive(directory: Path, rows: list[dict[str, Any]]) -> None:
    """Rows in canonical task order, byte-stable (gzip mtime 0), replaced atomically."""
    temporary = directory / "games.jsonl.gz.tmp"
    with open(temporary, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True) + "\n").encode())
    os.replace(temporary, directory / "games.jsonl.gz")
    (directory / "games.partial.jsonl").unlink(missing_ok=True)


def _store(directory: Path, row: dict[str, Any], replays: bool) -> dict[str, Any]:
    replay = row.pop("replay", None)
    if replays and replay is not None:
        row["replay_file"] = f"replays/{row['task_id']}.json.gz"
        target = directory / row["replay_file"]
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(gzip.compress(json.dumps(replay).encode(), mtime=0))
        os.replace(temporary, target)  # the row is written only after its replay is complete
    return row


def prepare(resolved: dict[str, Any], directory: Path, *, spec: dict[str, Any], spec_path: str | None
            ) -> dict[str, Any]:
    """Create the directory, or check that it holds this same experiment; returns the stored spec."""
    stored_path = directory / "spec.json"
    if stored_path.exists():
        try:
            stored = json.loads(stored_path.read_text())
        except ValueError as error:
            raise ExperimentError(f"{stored_path} is unreadable: {error}") from None
        try:
            intact = identity(stored) == stored.get("identity")
        except (TypeError, ValueError):
            intact = False
        if not intact:
            raise ExperimentError(f"{stored_path} was edited after the run started (its content no longer matches "
                                  "its identity); restore it or use another --output")
        if stored.get("identity") != resolved["identity"]:
            differing = sorted(key for key in set(stored) | set(resolved)
                               if key not in ("identity", "provenance", "workers", "behavior")
                               and stored.get(key) != resolved.get(key))
            old = (stored.get("code") or {}).get("policies", {})
            changed = [f"{name} {old[name]['policy_hash']} -> {policy['policy_hash']}"
                       for name, policy in resolved["code"]["policies"].items()
                       if name in old and old[name].get("policy_hash") != policy["policy_hash"]]
            raise ExperimentError(f"{directory} holds a different experiment (differs in: "
                                  f"{', '.join(differing) or 'identity'})"
                                  + (f"; policy code changed since the run started: {', '.join(changed)}"
                                     if changed else "") + "; use another --output")
        return stored
    if directory.exists() and any(directory.iterdir()):
        raise ExperimentError(f"{directory} exists and is not an experiment directory")
    directory.mkdir(parents=True, exist_ok=True)
    stored = {**resolved, "provenance": _provenance(spec, spec_path)}
    _write_json(stored_path, stored)  # question and primary metric are on disk before the first game
    return stored


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")
    os.replace(temporary, path)


def run(spec: dict[str, Any], output: str | Path | None = None, *, workers: int | None = None,
        spec_path: str | None = None, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Run (or resume) an experiment; returns the stored spec plus this run's counts."""
    resolved = resolve(spec)
    directory = Path(output) if output is not None else default_output(resolved["name"])
    if resolved.get("purpose") == "holdout":
        from . import overfit
        conflicts = overfit.holdout_conflicts(resolved)
        if conflicts:  # refused before anything is written: the boards are not fresh for this candidate
            raise SpecError(conflicts)
    stored = prepare(resolved, directory, spec=spec, spec_path=spec_path)
    tasks = expand(resolved)
    order = _task_order(tasks)
    existing = _read_rows(directory)
    problems = [problem for row in existing for problem in row_problems(row, tasks, resolved, directory)]
    if problems:
        raise ExperimentError(f"{directory} holds rows that do not match this experiment's tasks: "
                              + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
    if (directory / "games.partial.jsonl").exists():  # a stopped run: merge first, so appends start clean
        _write_archive(directory, sorted(existing, key=lambda row: order[row["task_id"]]))
    finished = {row["task_id"] for row in existing}
    pending = [task for task in tasks if task["task_id"] not in finished]
    if workers is None:
        workers = spec.get("workers") or (1 if headless.EXTERNAL_POLICIES & set(resolved["lineup"])
                                          else os.cpu_count() or 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if "behavior" not in stored:  # once per directory; cached per (policy_hash, bank) across experiments
        hashes = {name: policy["policy_hash"] for name, policy in resolved["code"]["policies"].items()}
        found = fingerprints.cached_fingerprints(hashes, resolved["rules"], cache=home() / ".fingerprints",
                                                 workers=workers)
        stored["behavior"] = {name: fingerprints.summary(value) for name, value in sorted(found.items())}
    git = _git()
    status, reason = _status(git, spec_path, spec)
    entry = {"id": f"run-{len(stored['provenance']['runs'])}", "started": _now(), "finished": None,
             "workers": workers, "tasks_run": 0,
             "tasks_skipped": len(tasks) - len(pending), "git": git, "status": status, "status_reason": reason}
    stored["provenance"]["runs"].append(entry)
    _write_json(directory / "spec.json", stored)
    replays = resolved["record"]["replays"]
    if replays:
        (directory / "replays").mkdir(exist_ok=True)
    if pending and resolved.get("purpose") == "holdout":
        from . import overfit
        overfit.record_holdout(stored, directory)  # consumed from the first game on, even if stopped
    with open(directory / "games.partial.jsonl", "a") as partial:
        def done(row: dict[str, Any]) -> None:
            row["invocation"] = entry["id"]  # status follows the invocations that wrote rows, even unfinished
            partial.write(json.dumps(_store(directory, row, replays), sort_keys=True) + "\n")
            partial.flush()
            entry["tasks_run"] += 1
            if progress:
                progress(entry["tasks_run"], len(pending))
        _parallel(run_task, pending, workers, resolved, done=done)
    _write_archive(directory, sorted(_read_rows(directory), key=lambda row: order[row["task_id"]]))
    entry["finished"] = _now()
    _write_json(directory / "spec.json", stored)
    report = write_report(directory)
    if pending:  # a rerun that found everything finished adds no line
        append_index(index_entry(stored, report, directory))
    analyses = run_analyses(spec, directory)  # after the report; writes COMPRESSION.md etc. into the directory
    return {"directory": str(directory), "tasks": len(tasks), "run": len(pending),
            "skipped": len(tasks) - len(pending), "spec": stored, "report": report, "analyses": analyses}


# ---------- the run index ----------

def _run_status(spec: dict[str, Any], rows: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """A directory is official only if every invocation that wrote rows to it was.

    Rows name their invocation, so an interrupted invocation (``tasks_run``
    never written) still counts; no-op invocations do not. Rows from before
    invocation ids fall back to ``tasks_run``.
    """
    wrote = {row.get("invocation") for row in rows or []}
    runs = [run for run in spec["provenance"]["runs"]
            if run.get("id") in wrote or (None in wrote or not rows) and run.get("tasks_run")]
    if not runs:
        return "exploratory", "no games played yet"
    reasons = sorted({run.get("status_reason", "") for run in runs if run.get("status") != "official"})
    return ("exploratory", "; ".join(reasons)) if reasons else ("official", "clean src/ and committed spec")


def index_entry(spec: dict[str, Any], report: dict[str, Any], directory: Path) -> dict[str, Any]:
    runs = spec["provenance"]["runs"]
    status, reason = report["header"]["status"]["status"], report["header"]["status"]["reason"]
    behavior = spec.get("behavior", {})
    strength = report["strength"]
    return {
        "name": spec["name"], "directory": str(Path(directory).resolve()), "identity": spec["identity"][:16],
        "started": runs[0]["started"], "finished": runs[-1]["finished"],
        "commit": (runs[-1]["git"] or {}).get("commit"), "dirty": (runs[-1]["git"] or {}).get("dirty"),
        "status": status, "status_reason": reason, "rules": fingerprints.rules_id(spec["rules"]),
        "target_vp": spec["rules"]["target_vp"], "board_mode": spec["boards"]["mode"],
        "games": report["integrity"]["finished"], "decided_games": strength["games"],
        "policies": [{"name": name, "policy_hash": spec["code"]["policies"][name]["policy_hash"],
                      "behavior_hash": behavior.get(name, {}).get("behavior_hash"),
                      "win_rate": p["win_rate"], "excess": p["excess"],
                      "excess_ci95": p["excess_board_bootstrap95"] or p["excess_wilson95"],
                      "interval": "board bootstrap" if p["excess_board_bootstrap95"] else
                                  "wilson" if p["excess_wilson95"] else None}
                     for name, p in strength["policies"].items()]}


def append_index(entry: dict[str, Any], path: Path | None = None) -> None:
    path = path or index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")


def read_index(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or index_path()
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    return entries


def format_index(entries: list[dict[str, Any]], *, policy: str | None = None, rules: str | None = None) -> str:
    """One line per run and policy; a policy name seen with several hashes is flagged (``*``)."""
    shown = [e for e in entries if (rules is None or e["rules"] == rules)
             and (policy is None or any(p["name"] == policy for p in e["policies"]))]
    versions: dict[str, Counter] = defaultdict(Counter)
    for entry in shown:
        for p in entry["policies"]:
            versions[p["name"]][p["policy_hash"]] += 1
    lines = [f"{'finished':<26}{'name':<24}{'status':<12}{'rules':<12}{'games':>6}  {'policy@hash':<34}"
             f"{'behaviour':<14}{'win%':>7}{'excess':>8}  95%"]
    for entry in shown:
        for p in entry["policies"]:
            if policy is not None and p["name"] != policy:
                continue
            flag = "*" if len(versions[p["name"]]) > 1 else " "
            ci = p.get("excess_ci95")
            lines.append(f"{str(entry['finished']):<26}{entry['name'][:23]:<24}{entry['status']:<12}"
                         f"{entry['rules']:<12}{entry['games']:>6} {flag}{(p['name'] + '@' + p['policy_hash'])[:33]:<34}"
                         f"{str(p.get('behavior_hash')):<14}{_pct(p['win_rate']):>7}{_signed(p['excess']):>8}  "
                         f"{_signed_ci(ci)}")
    for name, hashes in sorted(versions.items()):
        if len(hashes) > 1:
            lines.append(f"* {name} has {len(hashes)} versions here: "
                         + ", ".join(f"{h} ({n} run{'s' if n > 1 else ''})" for h, n in hashes.most_common()))
    return "\n".join(lines)


# ---------- verification ----------

def row_problems(row: dict[str, Any], tasks: list[dict[str, Any]] | dict[str, dict[str, Any]],
                 resolved: dict[str, Any], directory: Path | None = None) -> list[str]:
    """How a stored row differs from the task it claims to be (empty when it matches).

    Checks the coordinates, seeds, board seed, seating and policy hashes, and,
    with ``directory``, the stored replay's game configuration.
    """
    by_id = tasks if isinstance(tasks, dict) else {task["task_id"]: task for task in tasks}
    task_id = row.get("task_id")
    task = by_id.get(task_id)
    if task is None:
        return [f"{task_id}: not a task of this experiment"]
    expected = {"board_index": task["board_index"], "dice_index": task["dice_index"], "rotation": task["rotation"],
                "seed": task["seed"], "board_seed": task["board_seed"], "seats": task["seats"],
                "policy_hashes": [resolved["code"]["policies"][name]["policy_hash"] for name in task["seats"]]}
    problems = [f"{task_id}: {key} {row.get(key)!r}, expected {value!r}"
                for key, value in expected.items() if row.get(key) != value]
    if directory is not None and row.get("replay_file") and not problems:
        try:
            replay = game_stats._read_json_documents(Path(directory) / row["replay_file"])[0]
        except Exception as error:
            return [f"{task_id}: unreadable replay: {type(error).__name__}: {error}"]
        rules = resolved["rules"]
        config = {"scenario": rules["scenario"], "players": rules["players"], "seed": task["seed"],
                  "board_seed": task["board_seed"], "max_steps": rules["max_steps"],
                  "cities_knights": rules["cities_knights"], "target_score": rules["target_vp"],
                  "domestic_trade": rules["domestic_trade"],
                  "turn_rule": rules["turn_rule"] if rules["players"] >= 5 else None,
                  "engine": "rust-catan-v1" if resolved["backend"] == "rust" else None,
                  "isolated_dice_rng": True if rules.get("isolated_dice_rng") else None}
        actual = {**replay, "domestic_trade": replay.get("domestic_trade", True)}
        problems += [f"{task_id}: replay {key} {actual.get(key)!r}, expected {value!r}"
                     for key, value in config.items() if actual.get(key) != value]
    return problems


def verify_task(row: dict[str, Any], directory: str, tasks: dict[str, dict[str, Any]],
                resolved: dict[str, Any]) -> dict[str, Any]:
    """Re-replay one stored game (worker entry point) and compare its box score with the stored one."""
    result = {"task_id": row["task_id"]}
    problems = row_problems(row, tasks, resolved, Path(directory))
    if problems:
        return {**result, "status": "failed", "reason": "; ".join(problems)}
    try:
        record = game_stats.record_from_headless_row(row, base=Path(directory))
    except game_stats.Unsupported as error:  # errored games and rows stored without a replay
        return {**result, "status": "skipped", "reason": str(error)}
    except Exception as error:  # a missing, cut or corrupt replay fails this game, not the batch
        return {**result, "status": "failed", "reason": f"unreadable replay: {type(error).__name__}: {error}"}
    box = game_stats.analyze(record)
    if box["status"] != "ok":
        return {**result, "status": "failed", "reason": f"{box['status']}: {box.get('reason')}"}
    if _box_content(json.loads(json.dumps(box))) != _box_content(row.get("stats")):
        return {**result, "status": "failed", "reason": "the replayed box score differs from the stored one"}
    return {**result, "status": "ok", "verified": box["verified"]}


def _box_content(box: Any) -> Any:
    """A box score without how it was checked (a live native game vs a native replay) or its timing."""
    if not isinstance(box, dict):
        return box
    game = {k: v for k, v in (box.get("game") or {}).items() if k != "native_check"}
    return {**{k: v for k, v in box.items() if k not in ("verified", "analysis_seconds")}, "game": game}


def verify(directory: str | Path, *, workers: int | None = None) -> dict[str, Any]:
    """Every stored row against its task and replay configuration, then re-replayed against its box score."""
    directory = Path(directory)
    spec, rows = _load(directory)
    if identity(spec) != spec.get("identity"):
        raise ExperimentError(f"{directory / 'spec.json'} was edited after the run (content does not match its "
                              "identity)")
    tasks = {task["task_id"]: task for task in expand(spec)}
    results: list[dict[str, Any]] = []
    _parallel(verify_task, rows, workers or os.cpu_count() or 1, str(directory), tasks, spec, done=results.append)
    results.sort(key=lambda item: item["task_id"])
    counts = Counter(item["status"] for item in results)
    return {"games": len(rows), "ok": counts["ok"], "failed": counts["failed"], "skipped": counts["skipped"],
            "problems": [item for item in results if item["status"] != "ok"]}


# ---------- the report ----------

def _load(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        spec = json.loads((directory / "spec.json").read_text())
    except (OSError, ValueError) as error:
        raise ExperimentError(f"{directory} has no readable spec.json: {error}") from None
    order = _task_order(expand(spec))
    rows = sorted(_read_rows(directory), key=lambda row: order.get(row["task_id"], len(order)))
    return spec, rows


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _boards_of(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({row["board_index"] for row in rows})


def _board_draws(boards: list[int]) -> list[Counter]:
    """The board-clustered bootstrap's resamples: boards drawn with replacement, fixed seed.

    One board has no board-level replication, so it gets no draws.
    """
    rng = random.Random(BOOTSTRAP_SEED)
    draws = BOOTSTRAP_DRAWS if len(boards) >= 2 else 0
    return [Counter(rng.choices(boards, k=len(boards))) for _ in range(draws)]


def _interval(values: list[float]) -> list[float] | None:
    """Percentile 95% interval of bootstrap samples, ignoring NaN (a draw with no data)."""
    values = sorted(v for v in values if v == v)
    if not values:
        return None
    return [round(game_stats._quantile(values, 0.025), 4), round(game_stats._quantile(values, 0.975), 4)]


def _bootstrap(rows: list[dict[str, Any]], policies: list[str], fair: float) -> dict[str, Any]:
    """Board-clustered percentile intervals: resample boards with replacement (fixed seed)."""
    boards = _boards_of(rows)
    wins = {p: defaultdict(int) for p in policies}
    seats = {p: defaultdict(int) for p in policies}
    for row in rows:
        for name in row["seats"]:
            seats[name][row["board_index"]] += 1
        if row["winner_policy"] is not None:
            wins[row["winner_policy"]][row["board_index"]] += 1
    samples: dict[str, list[float]] = {p: [] for p in policies}
    draws = _board_draws(boards)
    for drawn in draws:
        for p in policies:
            n = sum(seats[p][b] * k for b, k in drawn.items())
            samples[p].append(sum(wins[p][b] * k for b, k in drawn.items()) / n if n else float("nan"))
    single = {p: _interval(samples[p]) for p in policies}
    pairs = {}
    for i, a in enumerate(policies):
        for b in policies[i + 1:]:
            pairs[f"{a} - {b}"] = _interval([x - y for x, y in zip(samples[a], samples[b])])
    return {"boards": len(boards), "draws": len(draws), "seed": BOOTSTRAP_SEED,
            "win_rate": single,
            "excess": {p: None if ci is None else [round(ci[0] - fair, 4), round(ci[1] - fair, 4)]
                       for p, ci in single.items()},
            "pairs": pairs}


def _strength(spec: dict[str, Any], valid: list[dict[str, Any]]) -> dict[str, Any]:
    """Win rates over decided (completed) games; truncated games are censored and only counted.

    Wilson intervals treat seat-games as independent, so they are omitted for a
    policy that fills several seats of one game (its seats' outcomes are tied).
    """
    players = spec["rules"]["players"]
    policies = sorted(set(spec["lineup"]))
    fair = 1 / players
    decided = [row for row in valid if row["outcome"] == "completed"]
    boot = _bootstrap(decided, policies, fair)
    by_seed_group: dict[tuple[Any, Any], set[Any]] = defaultdict(set)
    group_rows: dict[tuple[Any, Any], int] = Counter()
    for row in decided:
        key = (row.get("board_index"), row.get("dice_index", 0))
        sig = row.get("fingerprint") or (row.get("winner"), row.get("turns"), tuple(row.get("true_scores") or ()))
        by_seed_group[key].add(sig)
        group_rows[key] += 1
    diverged_groups = {k for k, sigs in by_seed_group.items() if len(sigs) > 1 or group_rows[k] == 1}
    diverged_games = sum(group_rows[k] for k in diverged_groups)
    result = {"fair_share": round(fair, 4), "games": len(decided), "truncated_games": len(valid) - len(decided),
              "diverged_games": diverged_games,
              "bootstrap": {k: boot[k] for k in ("boards", "draws", "seed")}, "policies": {}, "pairs": {}}
    rates = {}
    for name in policies:
        seat_games = sum(row["seats"].count(name) for row in decided)
        wins = sum(row["winner_policy"] == name for row in decided)
        scores = [row["true_scores"][s] for row in decided for s, sat in enumerate(row["seats"]) if sat == name]
        rate = wins / seat_games if seat_games else None
        rates[name] = rate
        wilson = headless.wilson_interval(wins, seat_games) if spec["lineup"].count(name) == 1 else None
        result["policies"][name] = {
            "seat_games": seat_games, "wins": wins, "win_rate": _round(rate),
            "truncated_seat_games": sum(row["seats"].count(name) for row in valid) - seat_games,
            "excess": None if rate is None else round(rate - fair, 4),
            "win_rate_wilson95": wilson,
            "excess_wilson95": None if wilson is None else [round(wilson[0] - fair, 4), round(wilson[1] - fair, 4)],
            "win_rate_board_bootstrap95": boot["win_rate"][name],
            "excess_board_bootstrap95": boot["excess"][name],
            "mean_vp": _mean(scores)}
    for key, ci in boot["pairs"].items():
        a, b = key.split(" - ")
        diff = None if rates[a] is None or rates[b] is None else round(rates[a] - rates[b], 4)
        result["pairs"][key] = {"win_rate_difference": diff, "board_bootstrap95": ci}
    return result


# Per-game spread metrics: the table's competitiveness, not one policy's strength.
SPREAD_ROUNDS = (10, 15, 20)
LEADER_ROUNDS = (10, 15)
SPREAD_METRICS = ("final_sd", "win_margin", "first_minus_last", "close_finish",
                  *(f"sd_r{r}" for r in SPREAD_ROUNDS), *(f"leader_r{r}_wins" for r in LEADER_ROUNDS), "turns")
RATE_METRICS = frozenset({"close_finish", *(f"leader_r{r}_wins" for r in LEADER_ROUNDS)})


def _spread_skip(row: dict[str, Any]) -> str | None:
    """Why a row has no spread metrics, or ``None`` when it has them."""
    if row.get("outcome") == "error":
        return "errored"
    if (row.get("stats") or {}).get("status") != "ok":
        return "no_ok_box_score"
    if row.get("outcome") != "completed" or row["stats"]["game"].get("truncated"):
        return "truncated"
    if sum(bool(seat["outcome"]["won"]) for seat in row["stats"]["seats"]) != 1:
        return "no_single_winner"
    return None


def game_spread(row: dict[str, Any]) -> dict[str, Any]:
    """Spread metrics of one completed game with an ok box score (see ``_spread_skip``).

    ``sd_r<N>`` and ``leader_r<N>_wins`` are ``None`` when the game ended before
    round N (some seat has no ``vp_after_round`` entry for it; the box score
    takes that snapshot at the next round's first roll, so a game that ends
    during round N's last turn counts as not reaching it). The leader is
    every seat tied for most VP, so a tie counts as led by each tied seat.
    """
    outcomes = [seat["outcome"] for seat in row["stats"]["seats"]]
    vps = [o["vp"] for o in outcomes]
    winner = next(i for i, o in enumerate(outcomes) if o["won"])
    margin = vps[winner] - max(vp for i, vp in enumerate(vps) if i != winner)
    result: dict[str, Any] = {"final_sd": statistics.pstdev(vps), "win_margin": margin,
                              "first_minus_last": max(vps) - min(vps), "close_finish": margin <= 1}

    def at(number: int) -> list[int] | None:
        values = [o.get("vp_after_round", {}).get(str(number)) for o in outcomes]
        return None if any(v is None for v in values) else values

    for number in SPREAD_ROUNDS:
        values = at(number)
        result[f"sd_r{number}"] = None if values is None else statistics.pstdev(values)
    for number in LEADER_ROUNDS:
        values = at(number)
        result[f"leader_r{number}_wins"] = None if values is None else values[winner] == max(values)
    result["turns"] = row["turns"]
    return result


def _clustered(values: list[tuple[int, float]], draws: list[Counter]) -> dict[str, Any]:
    """Mean of (board, value) pairs and its board-clustered bootstrap 95% (boards drawn as in ``draws``)."""
    sums: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    for board, value in values:
        sums[board] += float(value)
        counts[board] += 1
    samples = []
    for drawn in draws:
        n = sum(counts[b] * k for b, k in drawn.items() if b in counts)
        samples.append(sum(sums[b] * k for b, k in drawn.items() if b in counts) / n if n else float("nan"))
    return {"n": len(values), "mean": _mean([float(v) for _, v in values]),
            "board_bootstrap95": _interval(samples) if draws else None}


def _board_weighted(values: list[tuple[int, float]], draws: list[Counter]) -> dict[str, Any]:
    """Mean over boards of each board's mean value (every board weighs the same) and its bootstrap 95%."""
    by_board: dict[int, list[float]] = defaultdict(list)
    for board, value in values:
        by_board[board].append(float(value))
    means = {board: statistics.fmean(v) for board, v in by_board.items()}
    samples = []
    for drawn in draws:
        n = sum(k for b, k in drawn.items() if b in means)
        samples.append(sum(means[b] * k for b, k in drawn.items() if b in means) / n if n else float("nan"))
    return {"n": len(values), "boards": len(means), "mean": _mean(list(means.values())),
            "board_bootstrap95": _interval(samples) if draws else None}


def _competitiveness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run means of the per-game spread metrics, each with a board-clustered bootstrap 95%.

    Boards are the eligible games' boards and are resampled exactly as in the
    strength section (same seed, same draws). Round metrics use only the games
    that reached that round; ``n`` says how many.
    """
    games, skipped = [], Counter()
    for row in rows:
        reason = _spread_skip(row)
        if reason:
            skipped[reason] += 1
        else:
            games.append((row["board_index"], game_spread(row)))
    boards = sorted({board for board, _ in games})
    draws = _board_draws(boards)
    metrics = {key: _clustered([(board, m[key]) for board, m in games if m[key] is not None], draws)
               for key in SPREAD_METRICS}
    return {"games": len(games), "skipped": dict(sorted(skipped.items())),
            "bootstrap": {"boards": len(boards), "draws": len(draws), "seed": BOOTSTRAP_SEED},
            "metrics": metrics}


def compare_spread(directory_a: str | Path, directory_b: str | Path) -> dict[str, Any]:
    """Paired A - B spread metrics of two runs over the same tasks (games paired by ``task_id``).

    Every pair must have the same game and board seeds, and the same layout
    hash when both box scores are ok, or this raises ``ExperimentError``. A pair counts for a metric only when both
    games have it (both eligible, both reached the round). The difference is
    averaged per board first, then over boards (each board weighs the same,
    and so do the paired A and B means shown with it, so A - B is exact);
    boards are resampled as in the strength section.
    """
    _, rows_a = _load(Path(directory_a))
    _, rows_b = _load(Path(directory_b))
    by_task_b = {row["task_id"]: row for row in rows_b}
    tasks_a = {row["task_id"] for row in rows_a}
    common = [row for row in rows_a if row["task_id"] in by_task_b]
    mismatched, reseeded, pairs, skipped = [], [], [], Counter()
    for a in common:
        b = by_task_b[a["task_id"]]
        if (a.get("seed"), a.get("board_seed")) != (b.get("seed"), b.get("board_seed")):
            reseeded.append(a["task_id"])  # same coordinates, different dice or board stream
            continue
        box_a, box_b = a.get("stats") or {}, b.get("stats") or {}
        if box_a.get("status") == "ok" and box_b.get("status") == "ok":
            if box_a["game"]["board"]["layout_hash"] != box_b["game"]["board"]["layout_hash"]:
                mismatched.append(a["task_id"])
                continue
        reasons = [f"{side}_{reason}" for side, reason in (("a", _spread_skip(a)), ("b", _spread_skip(b))) if reason]
        if reasons:
            skipped["+".join(reasons)] += 1
            continue
        pairs.append((a["board_index"], game_spread(a), game_spread(b)))
    if reseeded:
        raise ExperimentError(f"{len(reseeded)} paired tasks have different game or board seeds in the two runs, "
                              f"so they are not paired games: {', '.join(reseeded[:10])}")
    if mismatched:
        raise ExperimentError(f"{len(mismatched)} paired tasks have different board layouts in the two runs, "
                              f"so they are not paired games: {', '.join(mismatched[:10])}")
    boards = sorted({board for board, _, _ in pairs})
    draws = _board_draws(boards)
    metrics = {}
    for key in SPREAD_METRICS:
        both = [(board, ma[key], mb[key]) for board, ma, mb in pairs if ma[key] is not None and mb[key] is not None]
        diff = _board_weighted([(board, float(x) - float(y)) for board, x, y in both], draws)
        metrics[key] = {"n": diff["n"], "boards": diff["boards"],
                        "a_mean": _board_weighted([(board, x) for board, x, _ in both], [])["mean"],
                        "b_mean": _board_weighted([(board, y) for board, _, y in both], [])["mean"],
                        "difference": diff["mean"], "board_bootstrap95": diff["board_bootstrap95"]}
    return {"a": str(directory_a), "b": str(directory_b), "paired_games": len(pairs),
            "only_a": len(tasks_a - set(by_task_b)), "only_b": len(set(by_task_b) - tasks_a),
            "skipped": dict(sorted(skipped.items())),
            "bootstrap": {"boards": len(boards), "draws": len(draws), "seed": BOOTSTRAP_SEED},
            "metrics": metrics}


def _seat_position(spec: dict[str, Any], valid: list[dict[str, Any]]) -> dict[str, Any]:
    players = spec["rules"]["players"]
    valid = [row for row in valid if row["outcome"] == "completed"]  # decided games, as in the strength section
    by_seat = [{"games": len(valid), "wins": sum(row["winner"] == s for row in valid)} for s in range(players)]
    for entry in by_seat:
        entry["win_rate"] = _round(entry["wins"] / entry["games"]) if entry["games"] else None
    by_policy = {}
    for name in sorted(set(spec["lineup"])):
        cells = []
        for seat in range(players):
            sat = [row for row in valid if row["seats"][seat] == name]
            wins = sum(row["winner"] == seat for row in sat)
            cells.append({"seat_games": len(sat), "wins": wins, "win_rate": _round(wins / len(sat)) if sat else None})
        by_policy[name] = cells
    return {"by_seat": by_seat, "by_policy": by_policy}


def _per_board(spec: dict[str, Any], valid: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for board in _boards_of(valid):
        rows = [row for row in valid if row["board_index"] == board]
        boxes = [row["stats"] for row in rows if (row.get("stats") or {}).get("status") == "ok"]
        first = boxes[0]["game"]["board"] if boxes else {}
        result.append({
            "board_index": board, "board_seed": rows[0].get("board_seed"), "games": len(rows),
            "wins": dict(sorted(Counter(row["winner_policy"] for row in rows if row["winner_policy"]).items())),
            "seat_wins": [sum(row["winner"] == s for row in rows) for s in range(spec["rules"]["players"])],
            "truncated": sum(row["outcome"] == "truncated" for row in rows),
            "pips_by_resource": first.get("pips_by_resource"),
            "layout_hashes": sorted({box["game"]["board"]["layout_hash"][:12] for box in boxes})})
    return result


def _seat_entries(rows: list[dict[str, Any]], *, completed_only: bool = False) -> list[tuple[str, dict, dict]]:
    """(policy label, seat box, whole box score) for every seat of every ok box score."""
    result = []
    for row in rows:
        box = row.get("stats") or {}
        if box.get("status") != "ok" or (completed_only and box["game"]["truncated"]):
            continue
        for seat in box["seats"]:
            result.append((seat["label"], seat, box))
    return result


def _placements(entries: list[tuple[str, dict, dict]]) -> dict[str, Any]:
    result = {}
    for name in sorted({label for label, _, _ in entries}):
        mine = [(seat, box) for label, seat, box in entries if label == name]
        by_pick: dict[int, list[int]] = defaultdict(list)
        lost: list[int] = []
        for seat, box in mine:
            for pick in box["game"]["placements"]:
                if pick["seat"] == seat["seat"] and pick["rank"] is not None:
                    by_pick[pick["pick"]].append(pick["rank"])
                    lost.append(pick["best_pips"] - pick["pips"])
        placements = [seat["placements"] for seat, _ in mine]
        result[name] = {
            "seat_games": len(mine),
            "mean_rank_by_pick": {str(k): _mean(v) for k, v in sorted(by_pick.items())},
            "mean_pips_below_best": _mean(lost),
            "start_pips": _mean([p["pips"] for p in placements]),
            "start_diversity": _mean([p["diversity"] for p in placements]),
            "port_rate": _mean([float(bool(p["ports"])) for p in placements])}
    return result


def _trades(entries: list[tuple[str, dict, dict]]) -> dict[str, Any]:
    policies, matrix = {}, defaultdict(Counter)
    for name in sorted({label for label, _, _ in entries}):
        mine = [(seat, game) for label, seat, game in entries if label == name]
        player = [t for seat, _ in mine for t in seat["trading"]["detail"]["player_trades"]]
        bank = [t for seat, _ in mine for t in seat["trading"]["detail"]["bank_trades"]]
        rates = Counter(t["rate"] for t in bank)
        policies[name] = {
            "seat_games": len(mine),
            "player_trades_per_game": _round(len(player) / len(mine)) if mine else None,
            "player_trade_to_build_rate": _round(sum(t["trade_to_build"] for t in player) / len(player)) if player else None,
            "traded_with_leader_rate": _round(sum(t["partner_was_leader"] for t in player) / len(player)) if player else None,
            "traded_with_tied_leader_rate": (_round(sum(t.get("partner_tied_leader", False) for t in player)
                                                    / len(player)) if player else None),
            "proposed_share": _round(sum(t["role"] == "proposer" for t in player) / len(player)) if player else None,
            "bank_trades_per_game": _round(len(bank) / len(mine)) if mine else None,
            "bank_trades_per_game_by_rate": {rate: _round(count / len(mine)) for rate, count in sorted(rates.items())},
            "bank_trade_to_build_rate": _round(sum(t["trade_to_build"] for t in bank) / len(bank)) if bank else None}
    for label, seat, box in entries:  # partner matrix by policy pair, seen from the row policy's side
        for t in seat["trading"]["detail"]["player_trades"]:
            matrix[label][box["labels"][t["partner"]]] += 1
    return {"policies": policies, "partner_matrix": {a: dict(sorted(b.items())) for a, b in sorted(matrix.items())}}


def _trajectories(entries: list[tuple[str, dict, dict]]) -> tuple[dict[str, Any], dict[str, str]]:
    """Mean VP, hand and income per round over every seat-game; a finished game keeps its final state.

    Averaging only games still running would condition on survival (fast wins
    drop out of later rounds); ``running`` counts the games still in play. A
    policy with box scores recorded before ``final_state`` gets ``None`` and a
    reason: carrying a last round snapshot forward would understate finals.
    """
    result, unavailable = {}, {}
    for name in sorted({label for label, _, _ in entries}):
        seats = [seat for label, seat, _ in entries if label == name]
        legacy = sum("final_state" not in seat for seat in seats)
        if legacy:
            result[name] = None
            unavailable[name] = f"{legacy} seat-games have no final_state (recorded before it existed)"
            continue
        last = max((snapshot["round"] for seat in seats for snapshot in seat["rounds"]), default=0)
        points = []
        for number in range(1, last + 1):
            states, running = [], 0
            for seat in seats:
                snapshot = next((x for x in seat["rounds"] if x["round"] == number), None)
                running += snapshot is not None
                states.append(snapshot or seat["final_state"])
            points.append({"round": number, "games": len(states), "running": running,
                           "vp": _mean([x["vp"] for x in states]),
                           "hand": _mean([sum(x["hand"].values()) for x in states]),
                           "income": _mean([sum(x["income"].values()) for x in states])})
        result[name] = points
    return result, unavailable


def _dice(rows: list[dict[str, Any]], policies: dict[str, Any]) -> dict[str, Any]:
    fairness = [row["stats"]["game"]["dice"]["fairness"] for row in rows
                if (row.get("stats") or {}).get("status") == "ok"]
    values = [f["p_value"] for f in fairness if f["p_value"] is not None]
    bins = (("p<0.01", 0, 0.01), ("0.01-0.05", 0.01, 0.05), ("0.05-0.25", 0.05, 0.25), ("0.25-1", 0.25, 1.01))
    luck = {name: {"mean_luck": policy["metrics"]["luck"]["mean"], "win_rate_by_luck": policy["win_rate_by_luck"]}
            for name, policy in policies.items()}
    return {"games": len(values), "p_value_bins": {label: sum(lo <= v < hi for v in values) for label, lo, hi in bins},
            "share_below_0.05": _round(sum(v < 0.05 for v in values) / len(values)) if values else None,
            "mean_sevens": _mean([f["sevens"] for f in fairness]),
            "mean_sevens_expected": _mean([f["sevens_expected"] for f in fairness]),
            "luck_by_policy": luck}


def _timing(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_policy: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for name, entry in zip(row["seats"], row.get("timing") or []):
            if entry["decisions"]:
                per_policy[name].append(entry)
    return {name: {"decisions": sum(e["decisions"] for e in entries),
                   "mean_seconds": round(sum(e["total"] for e in entries) / sum(e["decisions"] for e in entries), 6),
                   "p95_seconds_median_game": round(statistics.median(e["p95"] for e in entries), 6),
                   "max_seconds": round(max(e["max"] for e in entries), 6)}
            for name, entries in sorted(per_policy.items())}


def _game_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        box = row.get("stats") or {}
        ok = box.get("status") == "ok"
        result.append({key: row.get(key) for key in ("task_id", "board_index", "dice_index", "rotation", "seed",
                                                      "board_seed", "seats", "outcome", "winner", "winner_policy",
                                                      "turns", "steps", "true_scores")}
                      | {"stats_status": box.get("status"),
                         "layout_hash": box["game"]["board"]["layout_hash"][:12] if ok else None,
                         "dice_p_value": box["game"]["dice"]["fairness"]["p_value"] if ok else None})
    return result


def build_report(directory: str | Path) -> dict[str, Any]:
    """The standard report, from ``spec.json`` and the stored rows only."""
    directory = Path(directory)
    spec, rows = _load(directory)
    valid = [row for row in rows if row["outcome"] != "error"]
    boxes = [row["stats"] for row in valid if isinstance(row.get("stats"), dict)]
    aggregate = game_stats.aggregate(boxes)
    aggregate.pop("analysis_seconds", None)  # timing: rows carry stats_seconds instead
    not_ok = [row["task_id"] for row in valid if (row.get("stats") or {}).get("status") != "ok"]
    checks = aggregate["checks"]
    layouts = {box["game"]["board"]["layout_hash"] for box in boxes if box.get("status") == "ok"}
    warnings = []
    if len(rows) < spec["tasks"]:
        warnings.append(f"incomplete: {len(rows)} of {spec['tasks']} tasks finished (rerun `run` to resume)")
    if spec["boards"]["mode"] == "scenario" or len(layouts) == 1:
        warnings.append("single fixed layout: every game used one terrain/number layout, so this is a one-board "
                        "result, not a varied-board one")
    if len(rows) != len(valid):
        warnings.append(f"{len(rows) - len(valid)} games errored and are excluded")
    truncated = sum(row["outcome"] == "truncated" for row in valid)
    if truncated:
        warnings.append(f"{truncated} games hit the decision cap: censored, excluded from win rates and seat "
                        "position (box-score metrics show them as their own stratum)")
    if not_ok:
        warnings.append(f"{len(not_ok)} finished games have no verified box score: {', '.join(not_ok[:10])}")
    for key in ("unattributed_cards", "bank_unattributed_cards", "waterfall_mismatches", "unreconciled_games"):
        if checks[key]:
            warnings.append(f"box-score check failed: {key} = {checks[key]} (must be 0)")
    if headless.EXTERNAL_POLICIES & set(spec["lineup"]):
        warnings.append("external policies (jev) are not seed-reproducible")
    completed = [row for row in valid if row["outcome"] == "completed"]
    censored = [row for row in valid if row["outcome"] == "truncated"]
    completed_entries, censored_entries = _seat_entries(completed), _seat_entries(censored)
    runs = spec["provenance"]["runs"]
    return {
        "schema_version": SCHEMA_VERSION,
        "header": {"name": spec["name"], "question": spec["question"], "primary_metric": spec["primary_metric"],
                   "rules": spec["rules"], "boards": spec["boards"], "dice_per_board": spec["dice_per_board"],
                   "lineup": spec["lineup"], "seating": spec["seating"], "backend": spec["backend"],
                   "tasks": spec["tasks"], "identity": spec["identity"],
                   "policy_hashes": {name: policy["policy_hash"] for name, policy in spec["code"]["policies"].items()},
                   "behavior": spec.get("behavior", {}),
                   "status": dict(zip(("status", "reason"), _run_status(spec, rows))),
                   "provenance": {"git": spec["provenance"]["git"], "python": spec["provenance"]["python"],
                                  "cpus": spec["provenance"]["cpus"], "engine": spec["code"]["engine"],
                                  "first_started": runs[0]["started"] if runs else None,
                                  "last_finished": runs[-1]["finished"] if runs else None, "runs": len(runs)}},
        "warnings": warnings,
        "integrity": {"tasks": spec["tasks"], "finished": len(rows),
                      "completed": sum(row["outcome"] == "completed" for row in rows),
                      "truncated": sum(row["outcome"] == "truncated" for row in rows),
                      "errored": len(rows) - len(valid), "box_scores": aggregate["status"],
                      "games_without_ok_box_score": not_ok, "distinct_layouts": len(layouts),
                      "checks": {key: checks[key] for key in ("unattributed_cards", "bank_unattributed_cards",
                                                              "waterfall_mismatches", "unreconciled_games")}},
        "strength": _strength(spec, valid),
        "competitiveness": _competitiveness(rows),  # errored rows are counted as skipped
        "seat_position": _seat_position(spec, valid),
        "per_board": _per_board(spec, valid),
        "box_score": {"policies": aggregate["policies"], "truncated_policies": aggregate["truncated_policies"]},
        "placements": _placements(completed_entries),
        "trades": _trades(completed_entries),
        **dict(zip(("trajectories", "trajectories_unavailable"), _trajectories(completed_entries))),
        "dice": _dice(completed, aggregate["policies"]),
        # Censored at the decision cap: the same summaries, never pooled with completed games.
        "truncated": {"games": len(censored),
                      **({"placements": _placements(censored_entries), "trades": _trades(censored_entries),
                          "dice": _dice(censored, aggregate["truncated_policies"])} if censored else {})},
        "timing": _timing(valid),
        "games": _game_rows(rows),
    }


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _ci(ci: list[float] | None) -> str:
    return "-" if ci is None else f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:+.1f}%"


def _signed_ci(ci: list[float] | None) -> str:
    return "-" if ci is None else f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    cell = lambda value: "-" if value is None else str(value)
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)]


def _placement_lines(placements: dict[str, Any], tag: Callable[[str], str]) -> list[str]:
    picks = sorted({k for p in placements.values() for k in p["mean_rank_by_pick"]}, key=int)
    return _table(["policy", "seat-games", *(f"rank pick {k}" for k in picks), "pips below best", "start pips",
                   "diversity", "port rate"],
                  [[tag(name), p["seat_games"], *(p["mean_rank_by_pick"].get(k) for k in picks),
                    p["mean_pips_below_best"], p["start_pips"], p["start_diversity"], _pct(p["port_rate"])]
                   for name, p in placements.items()])


def _trade_lines(trades: dict[str, Any], tag: Callable[[str], str]) -> list[str]:
    lines = _table(["policy", "player trades/game", "trade->build", "with leader", "tied leader", "proposed",
                    "bank trades/game", "bank by rate", "bank->build"],
                   [[tag(name), p["player_trades_per_game"], _pct(p["player_trade_to_build_rate"]),
                     _pct(p["traded_with_leader_rate"]), _pct(p["traded_with_tied_leader_rate"]),
                     _pct(p["proposed_share"]), p["bank_trades_per_game"],
                     " ".join(f"{r} {v}" for r, v in p["bank_trades_per_game_by_rate"].items()) or "-",
                     _pct(p["bank_trade_to_build_rate"])] for name, p in trades["policies"].items()])
    if trades["partner_matrix"]:
        partners = sorted({b for row in trades["partner_matrix"].values() for b in row})
        lines += ["", "Player trades by policy pair (row policy's side):", ""]
        lines += _table(["", *map(tag, partners)], [[tag(a), *(row.get(b, 0) for b in partners)]
                                                   for a, row in trades["partner_matrix"].items()])
    return lines


def _dice_lines(dice: dict[str, Any], tag: Callable[[str], str]) -> list[str]:
    return [f"Per-game chi-square vs 2d6 p-values over {dice['games']} games: "
            + ", ".join(f"{k} {v}" for k, v in dice["p_value_bins"].items())
            + f" (share below 0.05: {_pct(dice['share_below_0.05'])}, expect about 5%). "
            f"Mean 7s per game {dice['mean_sevens']} vs {dice['mean_sevens_expected']} expected. "
            "Seat rotations of a board share its dice seed, so these games are not independent dice draws.", "",
            *_table(["policy", "mean luck", "win rate luck>=1", "win rate luck<1"],
                    [[tag(name), d["mean_luck"], _pct(d["win_rate_by_luck"]["luck>=1"]["win_rate"]),
                      _pct(d["win_rate_by_luck"]["luck<1"]["win_rate"])]
                     for name, d in dice["luck_by_policy"].items()])]


def _spread_value(key: str, value: float | None, signed: bool = False) -> str:
    if value is None:
        return "-"
    if key in RATE_METRICS:
        return f"{100 * value:+.1f}pp" if signed else _pct(value)
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _spread_ci(key: str, ci: list[float] | None, signed: bool = False) -> str:
    if ci is None:
        return "-"
    return f"[{_spread_value(key, ci[0], signed)}, {_spread_value(key, ci[1], signed)}]"


def _bootstrap_note(boot: dict[str, Any]) -> str:
    return (f"board-clustered bootstrap over {boot['boards']} boards ({boot['draws']} draws, seed {boot['seed']})"
            if boot["draws"] else "no bootstrap (needs at least two boards)")


def _competitiveness_lines(section: dict[str, Any]) -> list[str]:
    skipped = ", ".join(f"{k} {v}" for k, v in section["skipped"].items()) or "none"
    lines = [f"Per-game VP spread (true VP) over {section['games']} completed games with an ok box score "
             f"(skipped: {skipped}); 95% = {_bootstrap_note(section['bootstrap'])}. `sd` = population stdev "
             "across seats; round metrics use only games that reached that round; a leader tie counts for "
             "every tied seat; close finish = win margin <= 1.", ""]
    return lines + _table(["metric", "games", "mean", "95%"],
                          [[key, m["n"], _spread_value(key, m["mean"]), _spread_ci(key, m["board_bootstrap95"])]
                           for key, m in section["metrics"].items()])


def format_compare_spread(result: dict[str, Any]) -> str:
    skipped = ", ".join(f"{k} {v}" for k, v in result["skipped"].items()) or "none"
    lines = ["# Competitiveness: A - B (paired by task)", "", f"- A: {result['a']}", f"- B: {result['b']}",
             f"- Paired games: {result['paired_games']} (only in A {result['only_a']}, only in B "
             f"{result['only_b']}; skipped pairs: {skipped})",
             f"- 95%: {_bootstrap_note(result['bootstrap'])}. A pair counts for a metric only when both games "
             "have it; A, B and A - B average per board first, then over boards (each board weighs the same), "
             "so they can differ slightly from the run reports' pooled means", ""]
    lines += _table(["metric", "pairs", "A (paired)", "B (paired)", "A - B", "95%"],
                    [[key, m["n"], _spread_value(key, m["a_mean"]), _spread_value(key, m["b_mean"]),
                      _spread_value(key, m["difference"], True), _spread_ci(key, m["board_bootstrap95"], True)]
                     for key, m in result["metrics"].items()])
    return "\n".join(lines) + "\n"


def format_report(report: dict[str, Any]) -> str:
    h, integrity, strength = report["header"], report["integrity"], report["strength"]
    rules, boards, prov = h["rules"], h["boards"], h["provenance"]
    hashes = h.get("policy_hashes", {})
    tag = lambda name: f"{name}@{hashes[name]}" if name in hashes else name  # which code played
    git = prov["git"] or {}
    dirty = (f" (dirty; src: {', '.join(git['dirty_src'][:5])}{' ...' if len(git['dirty_src']) > 5 else ''})"
             if git.get("dirty_src") else " (dirty outside src/)" if git.get("dirty") else "")
    lines = [f"# Experiment: {h['name']}", "",
             f"**Question:** {h['question']}  ", f"**Primary metric:** {h['primary_metric']}", "",
             f"- Rules: {rules['scenario']} {rules['players']}p{' C&K' if rules['cities_knights'] else ''}, "
             f"target {rules['target_vp']} VP, domestic trade {'on' if rules['domestic_trade'] else 'off'}, "
             f"turn rule {rules['turn_rule']}, cap {rules['max_steps']} decisions",
             f"- Boards: {boards['mode']}"
             + (f" ({boards['count']} boards from seed {boards['seed']}, algorithm {boards['algorithm']})"
                if boards["mode"] == "random" else f" (shipped layout; {boards['count']} seed groups)")
             + f", {h['dice_per_board']} dice seed(s) per board",
             f"- Lineup: {', '.join(map(tag, h['lineup']))} | seating {h['seating']} | backend {h['backend']}",
             f"- Tasks: {integrity['finished']} of {h['tasks']} finished",
             f"- Provenance: git {str(git.get('commit'))[:12]}{dirty}, Python {prov['python']}, "
             f"{prov['cpus']} CPUs, engine {prov['engine']['version']}, PYTHONHASHSEED=0, "
             f"started {prov['first_started']}, finished {prov['last_finished']} ({prov['runs']} run(s))",
             f"- Status: **{h['status']['status']}** ({h['status']['reason']})",
             "- Behaviour: " + (", ".join(f"{tag(name)} {b.get('behavior_hash') or b.get('skipped')}"
                                          for name, b in h["behavior"].items())
                                + f" (bank {next(iter(h['behavior'].values()))['bank']}"
                                + (", ad hoc" if any(b.get("bank_ad_hoc") for b in h["behavior"].values()) else "")
                                + ")" if h["behavior"] else "not computed"),
             f"- Spec identity: {h['identity'][:16]}", ""]
    if report["warnings"]:
        lines += ["## Warnings", "", *(f"- **{w}**" for w in report["warnings"]), ""]
    checks = integrity["checks"]
    status = integrity["box_scores"]
    lines += ["## Integrity", "",
              f"completed {integrity['completed']}, truncated {integrity['truncated']}, errored {integrity['errored']} | "
              f"box scores ok {status['ok']}, unreproducible {status['unreproducible']}, unsupported "
              f"{status['unsupported']}, error {status['error']} | unattributed cards {checks['unattributed_cards']} "
              f"(bank {checks['bank_unattributed_cards']}), waterfall mismatches {checks['waterfall_mismatches']}, "
              f"unreconciled {checks['unreconciled_games']} | distinct layouts {integrity['distinct_layouts']}", ""]
    boot = strength["bootstrap"]
    lines += ["## Strength", "",
              f"Fair share {_pct(strength['fair_share'])}. Wins / seat-games over {strength['games']} decided "
              f"games ({strength['truncated_games']} truncated games are censored and left out). Wilson 95% "
              f"treats seat-games as independent (omitted for a policy in several seats); the board-clustered "
              + (f"bootstrap resamples {boot['boards']} boards ({boot['draws']} draws, seed {boot['seed']})."
                 if boot["draws"] else "bootstrap needs at least two boards, so it is omitted."), ""]
    lines += _table(["policy", "seat-games", "wins", "win rate", "excess", "Wilson 95%", "excess board-bootstrap 95%",
                     "mean VP"],
                    [[tag(name), p["seat_games"], p["wins"], _pct(p["win_rate"]),
                      _signed(p["excess"]), _ci(p["win_rate_wilson95"]),
                      _signed_ci(p["excess_board_bootstrap95"]), p["mean_vp"]]
                     for name, p in strength["policies"].items()])
    metric = h["primary_metric"]
    value = {"win_rate_excess": lambda p: f"{_signed(p['excess'])} {_signed_ci(p['excess_board_bootstrap95'])}",
             "win_rate": lambda p: f"{_pct(p['win_rate'])} {_ci(p['win_rate_board_bootstrap95'])}",
             "mean_vp": lambda p: str(p["mean_vp"])}[metric]
    lines += ["", f"**Primary metric ({metric}):** "
              + "; ".join(f"{tag(name)} {value(p)}" for name, p in strength["policies"].items())]
    if strength["pairs"]:
        lines += ["", "Head-to-head (win-rate difference, board bootstrap 95%):", ""]
        lines += _table(["pair", "difference", "95%"],
                        [[" - ".join(map(tag, key.split(" - "))),
                          _signed(p["win_rate_difference"]),
                          _signed_ci(p["board_bootstrap95"])] for key, p in strength["pairs"].items()])
    if "competitiveness" in report:
        lines += ["", "## Competitiveness", "", *_competitiveness_lines(report["competitiveness"])]
    seat = report["seat_position"]
    lines += ["", "## Seat position", ""]
    lines += _table(["", *(f"seat {s}" for s in range(len(seat["by_seat"])))],
                    [["all", *(f"{_pct(e['win_rate'])} ({e['wins']}/{e['games']})" for e in seat["by_seat"])],
                     *([tag(name), *(f"{_pct(c['win_rate'])} ({c['wins']}/{c['seat_games']})" for c in cells)]
                       for name, cells in seat["by_policy"].items())])
    lines += ["", "## Per board", ""]
    names = sorted(strength["policies"])
    lines += _table(["board", "games", *(f"{tag(n)} wins" for n in names), "seat wins", "truncated",
                     "pips B/L/W/G/O", "layout"],
                    [[b["board_index"], b["games"], *(b["wins"].get(n, 0) for n in names),
                      "/".join(map(str, b["seat_wins"])), b["truncated"],
                      "/".join(str((b["pips_by_resource"] or {}).get(r, "-"))
                               for r in ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")),
                      ",".join(b["layout_hashes"])] for b in report["per_board"]])
    box = report["box_score"]
    lines += ["", "## Box score (means per seat-game)", ""]
    for title, policies in (("completed games", box["policies"]), ("truncated games", box["truncated_policies"])):
        if policies:
            tagged = {tag(name): policy for name, policy in policies.items()}
            lines += [f"[{title}]", "```", game_stats.format_policy_table(tagged),
                      game_stats.format_build_table(tagged), "```", ""]
    stratum = report["truncated"]
    censored = (f"Truncated games ({stratum['games']}, censored at the cap; never pooled with completed games):"
                if stratum["games"] else None)
    lines += ["## Placements (completed games)", "", *_placement_lines(report["placements"], tag)]
    if censored:
        lines += ["", censored, "", *_placement_lines(stratum["placements"], tag)]
    lines += ["", "## Trades (completed games)", "", *_trade_lines(report["trades"], tag)]
    if censored:
        lines += ["", censored, "", *_trade_lines(stratum["trades"], tag)]
    lines += ["", "## Trajectories (completed games: mean VP / hand / expected cards per roll; finished games keep "
              "their final state, `running` = games still in play)", ""]
    trajectories = {name: series for name, series in report["trajectories"].items() if series is not None}
    rounds = sorted({t["round"] for series in trajectories.values() for t in series})
    shown = [r for r in rounds if r in (1, 2, 3, 5) or r % 5 == 0 or r == rounds[-1]]
    lines += _table(["policy", *(f"r{r}" for r in shown)],
                    [[tag(name), *(next((f"{t['vp']}/{t['hand']}/{t['income']} ({t['running']}/{t['games']} running)"
                                         for t in series if t["round"] == r), "-") for r in shown)]
                     for name, series in trajectories.items()])
    lines += [f"- {tag(name)}: unavailable: {reason}" for name, reason in
              report.get("trajectories_unavailable", {}).items()]
    lines += ["", "## Dice (completed games)", "", *_dice_lines(report["dice"], tag)]
    if censored:
        lines += ["", censored, "", *_dice_lines(stratum["dice"], tag)]
    if report["timing"]:
        lines += ["", "## Timing (live; varies between runs)", ""]
        lines += _table(["policy", "decisions", "mean ms", "p95 ms (median game)", "max ms"],
                        [[tag(name), t["decisions"], f"{1000 * t['mean_seconds']:.2f}",
                          f"{1000 * t['p95_seconds_median_game']:.2f}", f"{1000 * t['max_seconds']:.1f}"]
                         for name, t in report["timing"].items()])
    return "\n".join(lines) + "\n"


def write_report(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    report = build_report(directory)
    _write_json(directory / "report.json", report)
    (directory / "report.md").write_text(format_report(report))
    return report


def comparable(value: Any) -> Any:
    """``value`` without live timing fields, for determinism checks."""
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k not in VOLATILE_FIELDS}
    if isinstance(value, list):
        return [comparable(v) for v in value]
    return value


# ---------- command line ----------

def _progress(started: float) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        step = max(1, total // 10)
        if done % step == 0 or done == total:
            print(f"[run] {done}/{total} games, {time.perf_counter() - started:.1f}s", file=sys.stderr, flush=True)
    return report


def _healthy(report: dict[str, Any]) -> bool:
    integrity = report["integrity"]
    return (not integrity["errored"] and not integrity["games_without_ok_box_score"]
            and not any(integrity["checks"].values()) and integrity["completed"] > 0)


def _fingerprint_command(args: argparse.Namespace) -> int:
    rules = fingerprints.parse_rules_id(args.rules)
    try:
        headless.resolve_policy(args.policy)
    except ValueError as error:
        raise SpecError([str(error)]) from None
    game = {"backend": "python", "scenario": rules["scenario"], "players": rules["players"],
            "cities_knights": rules["cities_knights"]}
    policy_hash = policy_hashes([args.policy], game, [])[args.policy]["policy_hash"]
    value = fingerprints.cached_fingerprints({args.policy: policy_hash}, rules, cache=home() / ".fingerprints",
                                             workers=args.workers)[args.policy]
    if args.output:
        args.output.write_text(json.dumps(value, indent=1) + "\n")
    if "skipped" in value:
        print(f"{args.policy}@{policy_hash}: skipped ({value['skipped']})")
        return 0
    print(f"{args.policy}@{policy_hash} behaviour {value['behavior_hash']} on bank {value['bank']}"
          f"{' (ad hoc)' if value['bank_ad_hoc'] else ''}: {len(value['positions'])} positions, "
          f"{value['errors']} errors" + (f" -> {args.output}" if args.output else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.experiments", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run or resume a spec, then write the report")
    run_parser.add_argument("spec", type=Path)
    run_parser.add_argument("--output", type=Path, help=f"output directory (default ${HOME_ENV} or "
                                                         "work/experiments, then /<name>)")
    run_parser.add_argument("--workers", type=int, help="processes (default: the spec's, else all cores)")
    run_parser.add_argument("--index", type=Path, help=f"run index to append to (default ${INDEX_ENV} or "
                                                        "<experiments dir>/index.jsonl)")
    report_parser = commands.add_parser("report", help="rebuild report.json and report.md from stored games")
    report_parser.add_argument("directory", type=Path)
    verify_parser = commands.add_parser("verify", help="re-replay every stored game and check its box score")
    verify_parser.add_argument("directory", type=Path)
    verify_parser.add_argument("--workers", type=int)
    fingerprint_parser = commands.add_parser("fingerprint", help="a policy's behaviour hash on a position bank")
    fingerprint_parser.add_argument("policy")
    fingerprint_parser.add_argument("--rules", default="base3p", help="bank rules, e.g. base3p, base4p, base3p-ck")
    fingerprint_parser.add_argument("--output", type=Path, help="also write the fingerprint (with actions) here")
    fingerprint_parser.add_argument("--workers", type=int)
    diff_parser = commands.add_parser("fingerprint-diff", help="compare two fingerprint files by phase")
    diff_parser.add_argument("a", type=Path)
    diff_parser.add_argument("b", type=Path)
    spread_parser = commands.add_parser("compare-spread", help="paired A - B competitiveness metrics of two runs")
    spread_parser.add_argument("a", type=Path)
    spread_parser.add_argument("b", type=Path)
    spread_parser.add_argument("--json", type=Path, help="also write the comparison as JSON here")
    bank_parser = commands.add_parser("bank", help="generate a position bank (maintainers: commit it)")
    bank_parser.add_argument("rules", help="e.g. base3p")
    bank_parser.add_argument("--output", type=Path, help="default experiments/banks/<rules>.json")
    bank_parser.add_argument("--workers", type=int)
    luck_parser = commands.add_parser("luck", help="luck-adjusted arm - control comparison (docs/EXPERIMENTS.md)")
    luck_parser.add_argument("directories", type=Path, nargs="+", help="run directories (pooled; same lineup)")
    luck_parser.add_argument("--arm", help="arm policy (lineup entry or factory name)")
    luck_parser.add_argument("--control", help="control policy")
    luck_parser.add_argument("--arm-positions", help="arm = these lineup indices, e.g. 0,1 (A-vs-A checks)")
    luck_parser.add_argument("--control-positions", help="control = these lineup indices")
    luck_parser.add_argument("--cache-dir", type=Path, required=True, help="where per-game luck is cached")
    luck_parser.add_argument("--json", type=Path, help="also write the result as JSON here")
    luck_parser.add_argument("--workers", type=int)
    luck_parser.add_argument("--limit", type=int, help="only the first N games per run")
    cf_parser = commands.add_parser("counterfactual", help="re-play sampled games from snapshots with fresh dice")
    cf_parser.add_argument("directory", type=Path)
    cf_parser.add_argument("--output", type=Path, required=True, help="JSON lines, one per sampled game (resumable)")
    cf_parser.add_argument("--boards", type=int, default=25, help="first N boards (all their rotations)")
    cf_parser.add_argument("--k", type=int, default=16, help="continuations per snapshot")
    cf_parser.add_argument("--rounds", default="0,5,10,15,20", help="snapshot rounds (0 = after setup)")
    cf_parser.add_argument("--workers", type=int)
    cf_parser.add_argument("--no-check", action="store_true", help="skip the exact-replay check")
    cf_parser.add_argument("--allow-divergence", action="store_true",
                           help="keep games whose re-play does not reproduce the stored game (wall-clock "
                                "policies); otherwise they are errors")
    ledger_parser = commands.add_parser("ledger", help="board-seed ledger: which specs and policies used which "
                                                       "boards; --check SPEC for one spec's overlap")
    ledger_parser.add_argument("--check", type=Path, help="report this spec's board overlap per arm")
    ledger_parser.add_argument("--arm", action="append", help="arm policy for --check (repeatable; default: the "
                                                              "candidate, else every lineup policy)")
    ledger_parser.add_argument("--no-hash", action="store_true", help="--check by policy name only (no probe)")
    ledger_parser.add_argument("--reused", action="store_true", help="only board seeds used by several specs")
    ledger_parser.add_argument("--policy", help="only board seeds used with this policy")
    ledger_parser.add_argument("--specs-dir", type=Path, help="default experiments/specs")
    ledger_parser.add_argument("--index", type=Path)
    ledger_parser.add_argument("--json", type=Path, help="also write the result as JSON here")
    gen_parser = commands.add_parser("generalization", help="overfitting audit report over dev/holdout/other cells")
    gen_parser.add_argument("config", type=Path)
    gen_parser.add_argument("--output", type=Path, help="default work/experiments/generalization/<name>")
    gen_parser.add_argument("--no-luck", action="store_true", help="raw differences only (no luck replays)")
    gen_parser.add_argument("--workers", type=int)
    audit_parser = commands.add_parser("audit-specs", help="write holdout audit specs for one candidate (no runs)")
    audit_parser.add_argument("spec", type=Path, help="the candidate's dev/official spec")
    audit_parser.add_argument("--candidate", required=True, help="the candidate's lineup entry")
    audit_parser.add_argument("--baseline", help="the control (default: the only other lineup policy)")
    audit_parser.add_argument("--boards", type=int, help="boards per audit spec (default: the dev spec's)")
    audit_parser.add_argument("--opponent", action="append", help="alternative opponents (default: MCTS and an "
                                                                  "older Builder for the mode)")
    audit_parser.add_argument("--players", type=int, action="append", help="other player counts")
    audit_parser.add_argument("--map", action="append", dest="maps", help="other maps (Seafarers)")
    audit_parser.add_argument("--dev-run", help="the dev run directory for the generalization config")
    audit_parser.add_argument("--out-dir", type=Path, help="default experiments/specs/audit/<spec name>")
    index_parser = commands.add_parser("index", help="list finished runs from the run index")
    index_parser.add_argument("--policy", help="only runs with this policy name")
    index_parser.add_argument("--rules", help="only runs with these rules, e.g. base3p")
    index_parser.add_argument("--index", type=Path)
    dyn_parser = commands.add_parser("dynamics", help="win/loss capitalization, comebacks and strategy archetypes")
    dyn_parser.add_argument("directories", type=Path, nargs="+")
    dyn_parser.add_argument("--candidate")
    dyn_parser.add_argument("--reference")
    dyn_parser.add_argument("--paired", type=Path)
    dyn_parser.add_argument("--draws", type=int, default=5000)
    dyn_parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    dyn_parser.add_argument("--out", type=Path, help="output directory for DYNAMICS.md + dynamics.json")
    args = parser.parse_args(argv)
    if getattr(args, "workers", None) is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if getattr(args, "index", None) is not None:
        os.environ[INDEX_ENV] = str(args.index)
    try:
        if args.command == "run":
            spec = load_spec(args.spec)
            started = time.perf_counter()
            result = run(spec, args.output, workers=args.workers, spec_path=str(args.spec),
                         progress=_progress(started))
            print(f"[run] {result['run']} new games, {result['skipped']} already finished, "
                  f"{time.perf_counter() - started:.1f}s -> {result['directory']}", file=sys.stderr)
            print(format_report(result["report"]))
            return 0 if _healthy(result["report"]) else 1
        if args.command == "report":
            report = write_report(args.directory)
            print(format_report(report))
            return 0 if _healthy(report) else 1
        if args.command == "verify":
            result = verify(args.directory, workers=args.workers)
            print(f"verify: {result['games']} games | ok {result['ok']} | failed {result['failed']} | "
                  f"skipped {result['skipped']}")
            for problem in result["problems"][:20]:
                print(f"  {problem['task_id']}: {problem['status']}: {problem.get('reason')}")
            return 0 if not result["failed"] and result["ok"] else 1
        if args.command == "fingerprint":
            return _fingerprint_command(args)
        if args.command == "fingerprint-diff":
            print(fingerprints.format_diff(fingerprints.diff(json.loads(args.a.read_text()),
                                                             json.loads(args.b.read_text()))))
            return 0
        if args.command == "compare-spread":
            result = compare_spread(args.a, args.b)
            if args.json:
                _write_json(args.json, result)
            print(format_compare_spread(result), end="")
            return 0
        if args.command == "bank":
            bank = fingerprints.generate_bank(fingerprints.parse_rules_id(args.rules), workers=args.workers)
            output = args.output or fingerprints.BANK_DIR / f"{bank['name']}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(bank, indent=1) + "\n")
            print(f"bank {bank['id']}: {len(bank['positions'])} positions -> {output}")
            return 0
        if args.command == "luck":
            from . import luck
            result = luck.luck_command(args.directories, arm=luck._group_spec(args.arm, args.arm_positions),
                                       control=luck._group_spec(args.control, args.control_positions),
                                       cache_dir=args.cache_dir, workers=args.workers or 1, limit=args.limit)
            if args.json:
                _write_json(args.json, {k: v for k, v in result.items()})
            print(luck.format_luck(result), end="")
            return 0
        if args.command == "counterfactual":
            from . import counterfactual
            summary = counterfactual.run_directory(args.directory, args.output, boards=args.boards, k=args.k,
                                                   rounds=[int(r) for r in args.rounds.split(",")],
                                                   workers=args.workers or 1, check=not args.no_check,
                                                   allow_divergence=args.allow_divergence)
            print(json.dumps(summary, indent=1))
            return 0
        if args.command == "ledger":
            from . import overfit
            if args.check:
                spec = load_spec(args.check)
                errors = validate(spec)
                if errors:
                    raise SpecError(errors)
                results = overfit.check_spec(spec, arms=args.arm, hashes=not args.no_hash,
                                             specs_dir=args.specs_dir, index=args.index)
                if args.json:
                    _write_json(args.json, results)
                print(overfit.format_check(spec, results), end="")
                return 1 if any(r["shared"] for r in results) else 0
            groups = overfit.ledger_groups(overfit.collect(specs_dir=args.specs_dir, index=args.index))
            if args.json:
                _write_json(args.json, groups)
            print(overfit.format_ledger(groups, reused_only=args.reused, policy=args.policy), end="")
            return 0
        if args.command == "generalization":
            from . import overfit
            config = load_spec(args.config)
            if args.no_luck and isinstance(config, dict):
                config["luck"] = False
            result = overfit.generalization(config, workers=args.workers or 1)
            output = args.output or home() / "generalization" / result["name"]
            overfit.write_generalization(result, output)
            print(overfit.format_generalization(result), end="")
            print(f"[generalization] -> {output}", file=sys.stderr)
            return 0
        if args.command == "audit-specs":
            from . import overfit
            written = overfit.write_audit_specs(args.spec, candidate=args.candidate, baseline=args.baseline,
                                                boards=args.boards, out_dir=args.out_dir, opponents=args.opponent,
                                                players=args.players, maps=args.maps, dev_run=args.dev_run)
            for path in written:
                print(path)
            return 0
        if args.command == "dynamics":
            from . import dynamics
            should_write = args.out is not None or len(args.directories) == 1
            result = dynamics.analyze_runs(
                args.directories, candidate=args.candidate, reference=args.reference,
                paired=args.paired, draws=args.draws, seed=args.seed, out=args.out, write=should_write,
            )
            print(dynamics.format_dynamics(result), end="")
            return 0
        print(format_index(read_index(), policy=args.policy, rules=args.rules))
        return 0
    except (SpecError, ValueError) as error:
        parser.error(str(error))
    except ExperimentError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
