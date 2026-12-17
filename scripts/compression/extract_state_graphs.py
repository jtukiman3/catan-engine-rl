"""Re-walk stored replays into compact state-GRAPH rows (state-compression milestone G1).

Same rows as ``extract_state_tokens.py`` (one per seat at every turn start,
seats in order), from ``state_graph.encode_graph`` of the row seat's own view.
Each chunk ``graphs/chunk-<first task id>.npz`` has the games of the matching
token chunk (same names, same games, same row order) and holds the
``state_graph.GraphTable`` arrays (statics once per game, small-int dynamics per
row, ragged occupancy) plus ``keys`` [rows, 5] int32 and ``won`` [rows] int8.
When ``--tokens DIR`` is given (default for seqval-bbb), every chunk's keys and
win labels must equal the token chunk's, or the run stops.

``topology.json`` holds the one topology of the corpus (node ids, players);
every game must share it. Games are re-verified against their stored
fingerprint, winner, scores and turns as in the token extraction.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import extract_state_tokens as est  # noqa: E402
from catan_engine import experiments as ex  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402

EXTRACTOR_VERSION = 1


def walk_graphs(replay: dict, board_index: int) -> dict:
    env = est._env_for(replay)
    players = replay["players"]
    top = None
    graphs, keys, seen = [], [], set()

    def maybe_rows() -> None:
        nonlocal top
        game = env.game
        if env.actor is not None and game.phase == "roll" and game.turn not in seen:
            seen.add(game.turn)
            for seat in range(players):
                view = env.observe(seat)["view"]
                if top is None:
                    top = sg.Topology.from_view(view)
                graphs.append(sg.encode_graph(view, top))
                keys.append((game.turn, seat, env.steps, game.current_player, board_index))

    maybe_rows()
    for decision in replay["decisions"]:
        if env.actor is None:
            raise est.Mismatch("replay has decisions after the game ended")
        env.step(decision["player"], decision["action"])
        maybe_rows()
    if env.failed is not None:
        raise est.Mismatch(f"engine failed during the re-walk: {env.failed}")
    if env.fingerprint() != replay["fingerprint"]:
        raise est.Mismatch("re-walked fingerprint differs from the stored replay")
    if not keys:
        raise est.Mismatch("no turn-start rows")
    game = env.game
    winner = game.winner if env.terminated else None
    keys = np.asarray(keys, np.int32)
    table = sg.GraphTable.from_graphs(graphs, np.zeros(len(graphs), np.int64))  # one game: statics must not change
    return {"table": table.a, "keys": keys, "won": (keys[:, 1] == (-1 if winner is None else winner)).astype(np.int8),
            "winner": winner, "final_vp": [game._score(i, reveal_vp=True) for i in range(players)],
            "turns": game.turn, "terminated": bool(env.terminated),
            "topology": {"hex_ids": top.hex_ids, "vertex_ids": top.vertex_ids, "edge_ids": top.edge_ids,
                         "players": top.players, "signature": top.signature()}}


def _task(args: tuple) -> dict:
    row, directory = args
    meta = {"task_id": row["task_id"], "board_index": row["board_index"]}
    started = time.perf_counter()
    try:
        if row["outcome"] != "completed" or not row.get("replay_file"):
            raise est.Mismatch(f"stored outcome {row['outcome']!r}")
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        result = walk_graphs(replay, int(row["board_index"]))
        if not result["terminated"] or result["winner"] != row["winner"]:
            raise est.Mismatch("winner / outcome differs from the stored row")
        if result["final_vp"] != row["true_scores"] or result["turns"] != row["turns"]:
            raise est.Mismatch("scores or turns differ from the stored row")
    except Exception as error:  # noqa: BLE001 - any failure stops the corpus
        return {**meta, "status": "failed", "reason": f"{type(error).__name__}: {error}"}
    return {**meta, **result, "status": "completed", "seconds": round(time.perf_counter() - started, 3)}


def _check_alignment(name: str, keys, won, offsets, tokens_chunk: Path) -> None:
    with np.load(tokens_chunk) as z:
        if not (np.array_equal(z["keys"], keys) and np.array_equal(z["won"].astype(np.int8), won)
                and np.array_equal(z["offsets"], offsets)):
            raise SystemExit(f"{name}: rows do not align with {tokens_chunk} (keys / won / offsets)")


def _write_chunk(path: Path, results: list[dict], tokens_chunk: Path | None) -> int:
    top = None
    tables: list[dict] = []
    for r in results:
        if top is None:
            top = r["topology"]
        elif r["topology"]["signature"] != top["signature"]:
            raise SystemExit(f"{r['task_id']}: topology differs from the chunk's")
        tables.append(r["table"])
    a = sg.concat_arrays(tables)
    keys = np.concatenate([r["keys"] for r in results])
    won = np.concatenate([r["won"] for r in results])
    offsets = np.cumsum([0] + [len(r["keys"]) for r in results]).astype(np.int64)
    if tokens_chunk is not None:
        _check_alignment(path.name, keys, won, offsets, tokens_chunk)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, offsets=offsets, keys=keys, won=won, **a)
    path.with_suffix(".json").write_text(json.dumps(
        {"extractor_version": EXTRACTOR_VERSION, "graph_version": sg.GRAPH_VERSION,
         "task_ids": [r["task_id"] for r in results],
         "games": [{"task_id": r["task_id"], "board_index": r["board_index"], "winner": r["winner"],
                    "turns": r["turns"], "seconds": r["seconds"]} for r in results]}))
    os.replace(temporary, path)
    return len(keys)


def extract(experiment_dir: Path, output_dir: Path, *, tokens_dir: Path | None, workers: int, chunk: int,
            limit: int | None) -> int:
    spec = json.loads((Path(experiment_dir) / "spec.json").read_text())
    rows = sorted(ex._read_rows(Path(experiment_dir)), key=lambda r: r["task_id"])
    if limit is not None:
        rows = rows[:limit]
    groups = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    names = [f"chunk-{g[0]['task_id']}.npz" for g in groups]
    if tokens_dir is not None:
        tsum = json.loads((Path(tokens_dir) / "extract.json").read_text())
        if tsum["chunk"] != chunk or tsum["experiment"]["identity"] != spec["identity"]:
            raise SystemExit("token extraction used another chunk size or experiment")
        if limit is None and tsum["chunk_files"] != names:
            raise SystemExit("token chunk names differ")
    out = Path(output_dir)
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    started, total_rows, status, topology = time.time(), 0, "completed", None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, (group, name) in enumerate(zip(groups, names)):
            path = out / "graphs" / name
            if path.exists() and path.with_suffix(".json").exists():
                manifest = json.loads(path.with_suffix(".json").read_text())
                if (manifest["task_ids"] != [r["task_id"] for r in group]
                        or manifest.get("extractor_version") != EXTRACTOR_VERSION
                        or manifest.get("graph_version") != sg.GRAPH_VERSION):
                    raise SystemExit(f"{path} holds other games or another version; delete {out} and rerun")
                with np.load(path) as z:
                    if tokens_dir is not None:  # resumed chunks are re-checked like fresh ones
                        _check_alignment(name, z["keys"], z["won"], z["offsets"], Path(tokens_dir) / "tokens" / name)
                    total_rows += len(z["keys"])
                continue
            results = list(pool.map(_task, [(r, str(experiment_dir)) for r in group]))
            failed = [r for r in results if r["status"] != "completed"]
            if failed:
                status = "stopped"
                (out / "mismatches.json").write_text(json.dumps(failed, indent=1))
                print(f"STOPPED at {name}: {len(failed)} failed, e.g. {failed[0]['reason']}", flush=True)
                break
            if topology is None:
                topology = results[0]["topology"]
                (out / "topology.json").write_text(json.dumps(topology))
            elif results[0]["topology"]["signature"] != topology["signature"]:
                raise SystemExit(f"{name}: topology differs from the corpus")
            tokens_chunk = Path(tokens_dir) / "tokens" / name if tokens_dir is not None else None
            total_rows += _write_chunk(path, results, tokens_chunk)
            elapsed = time.time() - started
            print(f"chunk {number + 1}/{len(groups)} {name}: {total_rows} rows, elapsed {elapsed / 60:.1f} min",
                  flush=True)
    summary = {"experiment": {"name": spec["name"], "identity": spec["identity"]}, "rules": spec["rules"],
               "games": len(rows), "chunk": chunk, "limit": limit, "chunk_files": names, "rows": total_rows,
               "status": status, "extractor_version": EXTRACTOR_VERSION, "graph_version": sg.GRAPH_VERSION,
               "tokens_dir": str(tokens_dir) if tokens_dir else None, "aligned_with_tokens": tokens_dir is not None,
               "dense_fields": sg.DENSE_FIELDS, "static_fields": sg.STATIC_FIELDS, "vertex_dyn": sg.VERTEX_DYN,
               "edge_dyn": sg.EDGE_DYN, "relations": sg.RELATIONS, "wall_seconds": round(time.time() - started, 1)}
    (out / "extract.json").write_text(json.dumps(summary, indent=1))
    return 0 if status == "completed" else 3


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--tokens", type=Path, default=None, help="token extraction to check row alignment against")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.workers > 3:
        raise SystemExit("at most 3 workers on this shared machine")
    return extract(args.experiment_dir, args.output_dir, tokens_dir=args.tokens, workers=args.workers,
                   chunk=args.chunk, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
