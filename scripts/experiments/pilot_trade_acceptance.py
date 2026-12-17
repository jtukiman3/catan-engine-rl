"""Audit every trade accept/reject decision in a finished ``experiments`` directory (exploratory pilot).

Usage (from the repository root):

    PYTHONPATH=src python scripts/pilot_trade_acceptance.py EXPERIMENT_DIR --output OUT_DIR [--max-games N]

Replays each stored game once (``catan_engine.trade_acceptance_audit``) and
writes, into a new ``OUT_DIR`` (an existing non-empty directory is refused):

* ``summary.json``: aggregate counts with denominators, errors, cap, timing, provenance;
* ``games.json``: one status line per game (ok / skipped / error, ending, seconds);
* ``offers.jsonl.gz``: one record per offer, with every response in order;
* ``responses.jsonl.gz``: one record per accept/reject decision (``decision_info``,
  ``heuristic``, ``recorded``, ``observed``); no other seat's hand;
* ``omniscient.jsonl.gz``: privileged per-response data (every hand, hidden VP), separate.

No counterfactual or rollout is run; ``observed`` blocks are not effects.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from catan_engine import trade_acceptance_audit as audit  # noqa: E402
from catan_engine import trader  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git() -> dict:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.rstrip("\n") if result.returncode == 0 else None
    source = git("status", "--porcelain", "--", "src")
    return {"commit": git("rev-parse", "HEAD"),
            "dirty_src": None if source is None else sorted(line[3:] for line in source.splitlines() if line)}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _jsonl_gz(path: Path, items: list[dict]) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as stream:
        for item in items:
            stream.write((json.dumps(item, sort_keys=True) + "\n").encode())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment", type=Path, help="finished experiments output directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the audit (never overwritten)")
    parser.add_argument("--max-games", type=int, default=None, help="audit only the first N rows (canonical order)")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} exists and is not empty; choose a new --output")
    if args.max_games is not None and args.max_games < 1:
        parser.error("--max-games must be positive")
    started, clock = _now(), time.perf_counter()
    spec = json.loads((args.experiment / "spec.json").read_text())
    rows = audit.read_rows(args.experiment)
    chosen = rows if args.max_games is None else rows[:args.max_games]
    results = []
    for index, row in enumerate(chosen, 1):
        results.append(audit.audit_game(row, args.experiment))
        print(f"\r{index}/{len(chosen)} games audited", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    summary = audit.aggregate(results)
    runs = spec.get("provenance", {}).get("runs", [])
    summary = {
        "schema": audit.AUDIT_SCHEMA,
        "status": "exploratory instrumentation pilot; no strength inference",
        "cap": {"max_games": args.max_games, "rows_in_experiment": len(rows), "rows_audited": len(chosen),
                "rows_not_audited_by_cap": len(rows) - len(chosen)},
        **summary,
        "provenance": {
            "command": [sys.executable, *sys.argv], "started": started, "finished": _now(),
            "wall_seconds": round(time.perf_counter() - clock, 3), "python": platform.python_version(),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"), "git": _git(),
            "code": {"trade_acceptance_audit.py": _sha256(Path(audit.__file__)),
                     "trader.py": _sha256(Path(trader.__file__)), "script": _sha256(Path(__file__))},
            "experiment": {"directory": str(args.experiment), "name": spec.get("name"),
                           "identity": spec.get("identity"), "rules": spec.get("rules"),
                           "boards": spec.get("boards"), "dice_per_board": spec.get("dice_per_board"),
                           "lineup": spec.get("lineup"),
                           "run_status": [{"id": r.get("id"), "status": r.get("status"),
                                           "status_reason": r.get("status_reason")} for r in runs],
                           "games_archive_sha256": _sha256(args.experiment / "games.jsonl.gz")}},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    games = [{k: r.get(k) for k in ("game_id", "status", "board_index", "dice_index", "rotation", "seed",
                                    "board_seed", "outcome", "winner", "ending", "decisions", "seconds",
                                    "error", "reason")} | {"offers": len(r.get("offers", [])),
                                                          "responses": len(r.get("responses", []))}
             for r in results]
    (args.output / "games.json").write_text(json.dumps(games, indent=1) + "\n")
    _jsonl_gz(args.output / "offers.jsonl.gz", [o for r in results for o in r.get("offers", [])])
    _jsonl_gz(args.output / "responses.jsonl.gz", [x for r in results for x in r.get("responses", [])])
    _jsonl_gz(args.output / "omniscient.jsonl.gz", [x for r in results for x in r.get("omniscient", [])])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"games": summary["games"], "offers": summary["offers"],
                      "responses": {k: v for k, v in summary["responses"].items() if not k.startswith("by_")},
                      "heuristic_matches": summary["heuristic"]["matches_recorded"],
                      "heuristic_available": summary["heuristic"]["available"]}, indent=1))
    healthy = (summary["games"]["audited"] > 0 and not summary["games"]["errored"]
               and not summary["games"]["skipped"] and not summary["heuristic"]["mismatches"])
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
