"""External AlphaBeta 3p panel of the Builder robustness study (docs/benchmarks/builder-robustness-2026-10-08.md).

Plays the tuned fixed Builder weights and the stock default Builder in every
seat of fresh Catanatron boards (board ``Random(773000000 + i)``) against two
upstream AlphaBeta players, through the pinned 2026-10-05 adapter
(``scripts/builder_tuning_external.py batch --verify`` in the isolated venv
``work/external-benchmark-20261005/venv``). Every game is replay-verified in
the upstream engine.

    python scripts/builder_robustness_external.py run --boards N [--workers 3]

Resumable and extendable: finished games are kept in
``work/builder-robustness-20261008/external/rows.jsonl`` keyed by a content
address of the task (seed, seat, exact weights, verify mode), so a 10-board
pilot followed by ``--boards 200`` replays nothing. A seal (git commit, adapter
script hashes, frozen-source and upstream digests, weight sha256) is written
before the first game and a later invocation must match it. Refuses to start
when ``src/`` or the adapter scripts are dirty.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "src"))
OUT = TREE / "work/builder-robustness-20261008/external"
EXT = TREE / "work/external-benchmark-20261005"
EXT_PY = EXT / "venv/bin/python"
EXT_SCRIPT = TREE / "scripts/training/builder_tuning_external.py"
ADAPTER_SCRIPTS = ("benchmark_external_catan.py", "benchmark_player_counts.py", "builder_tuning_external.py",
                   "builder_robustness_external.py")
SEED_BASE = 773000000
PLAYERS = 3
OPPONENT = "alphabeta"
WEIGHTS_FILE = "tuned-fixed-20261006.json"


def _tree_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(str(f.relative_to(folder)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def job_id(task: dict, early, late, verify: bool = True) -> str:
    key = {"task": task, "early": early, "late": late, "verify": verify}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]


def candidates():
    from catan_engine.builder_params import WEIGHTS_DIR, load_weights
    path = WEIGHTS_DIR / WEIGHTS_FILE
    data = load_weights(path)
    return [{"label": "default", "file": "stock", "sha256": None, "early": None, "late": None},
            {"label": "fixed", "file": WEIGHTS_FILE, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "early": data["early"], "late": data["late"]}]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(TREE), *args], capture_output=True, text=True, check=True).stdout.strip()


def seal_or_check(cands) -> dict:
    dirty = git("status", "--porcelain", "--", "src", *[f"scripts/{n}" for n in ADAPTER_SCRIPTS])
    if dirty:
        raise SystemExit(f"commit src/ and the adapter scripts first:\n{dirty}")
    seal = {"study": "builder-robustness-2026-10-08", "panel": "external_alphabeta3", "players": PLAYERS,
            "opponent": OPPONENT, "seed_base": SEED_BASE, "git_commit": git("rev-parse", "HEAD"),
            "candidates": [{k: c[k] for k in ("label", "file", "sha256")} for c in cands],
            "scripts_sha256": {n: hashlib.sha256((TREE / "scripts" / "training" / n).read_bytes()).hexdigest()
                               for n in ADAPTER_SCRIPTS},
            "frozen_source_digest": _tree_digest(EXT / "source/src"),
            "upstream_digest": _tree_digest(EXT / "upstream/catanatron"),
            "external_python": str(EXT_PY.resolve())}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "seal.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != json.loads(json.dumps(seal)):
            raise SystemExit("external panel already sealed with different code/manifest; refusing")
    else:
        path.write_text(json.dumps(seal, indent=1) + "\n")
    return seal


def load_rows(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def run(boards: int, workers: int) -> None:
    if not EXT_PY.exists():
        raise SystemExit(f"pinned Catanatron venv missing: {EXT_PY}")
    cands = candidates()
    seal_or_check(cands)
    tasks = []
    for cand in cands:
        for i in range(boards):
            for seat in range(PLAYERS):
                task = {"panel": "external_alphabeta3", "players": PLAYERS, "board": i, "seed": SEED_BASE + i,
                        "seat": seat, "opponent": OPPONENT}
                tasks.append((cand, task, job_id(task, cand["early"], cand["late"])))
    store = OUT / "rows.jsonl"
    done = load_rows(store)
    todo = [(c, t, k) for c, t, k in tasks if k not in done]
    print(json.dumps({"boards": boards, "games": len(tasks), "already_done": len(tasks) - len(todo)}), flush=True)
    if todo:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tasks_file = OUT / f"batch-{stamp}.tasks.jsonl"
        out_file = OUT / f"batch-{stamp}.out.jsonl"
        tasks_file.write_text("".join(json.dumps({"id": k, "seed": t["seed"], "count": t["players"], "seat": t["seat"],
                                                  "opponent": t["opponent"], "early": c["early"], "late": c["late"]})
                                      + "\n" for c, t, k in todo))
        started = time.time()
        subprocess.run([str(EXT_PY), str(EXT_SCRIPT), "batch", str(tasks_file), str(out_file), "--workers",
                        str(workers), "--verify"], check=True, env={**os.environ, "PYTHONHASHSEED": "0"})
        by_id = {(c, t, k)[2]: (c, t) for c, t, k in todo}
        with store.open("a") as sink:
            for line in out_file.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                cand, task = by_id[row["id"]]
                assert row["seed"] == task["seed"] and row["seat"] == task["seat"] and row["count"] == task["players"]
                assert row["verified"]
                record = {"id": row["id"], "label": cand["label"], **task,
                          "outcome": "completed" if row["complete"] else "truncated",
                          **{k: row[k] for k in ("won", "winner", "scores", "turns", "decisions", "actions",
                                                 "discard_cards", "mean_end_hand", "trace_sha256", "seconds")}}
                sink.write(json.dumps(record) + "\n")
                done[row["id"]] = record
        print(json.dumps({"new_games": len(todo), "seconds": round(time.time() - started)}), flush=True)
    rows = [done[k] for _, _, k in tasks]
    with gzip.open(OUT / "rows-alphabeta3.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    (OUT / "panel.json").write_text(json.dumps({
        "boards": boards, "games": len(rows), "seal_sha256": hashlib.sha256((OUT / "seal.json").read_bytes()).hexdigest(),
        "truncated": sum(r["outcome"] != "completed" for r in rows),
        "win_rate": {c["label"]: sum(r["won"] for r in rows if r["label"] == c["label"]) / max(1, sum(
            r["label"] == c["label"] for r in rows)) for c in cands},
        "mean_seconds": sum(r["seconds"] for r in rows) / len(rows)}, indent=1) + "\n")
    print((OUT / "panel.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--boards", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.boards, args.workers)


if __name__ == "__main__":
    main()
