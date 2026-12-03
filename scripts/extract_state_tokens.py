"""Re-walk stored experiment replays into chunked state-token rows (state-compression milestone 1b).

Rows are those of ``sequence_rows.walk_replay``: one per seat at every turn
start (the first time the game is in phase ``roll`` for a new ``turn``), seats
in order, so on base corpora they align row for row with the Builder-56
extracts. Inputs come only from ``state_tokens.encode_view`` of the row seat's
own view; every label array is omniscient and is never a model input.

Each chunk ``tokens/chunk-<first task id>.npz`` holds, for its games
concatenated (``offsets[g]:offsets[g+1]`` are game ``g``'s rows):

- ``tokens`` [rows, T, F] float16, ``types`` [rows, T] int8, ``mask`` [rows, T]
  bool, ``slots`` [rows, T] int16 (canonical slot, -1 = padding);
- ``flat`` [rows, flat_width] float16 (names in ``extract.json``'s ``flat_names``);
- ``keys`` [rows, 5] int32: turn, seat, step, current_player, board_index;
- ``won`` [rows] float32 (1 if the row's seat won), ``final_vp`` [rows] int16
  (the seat's true final VP), ``true_vp`` [rows] int16 (the seat's true VP now);
- ``vp_gain5`` [rows] float32: the seat's true VP at its row 5 rounds later
  (5 x players turn starts) minus now. NaN when that row does not exist, and
  ``vp_gain5_censor`` [rows] int8 says why: 0 observed, 1 the game ended
  (won) earlier, 2 the game was truncated earlier.

The sibling ``.json`` manifest lists the games (task id, board, seed, winner,
final VP, turns, fingerprint, seconds). Every game must reproduce its stored
fingerprint, winner, true scores and turn count. Any game that does not (or
that fails to re-walk) stops the corpus before its chunk is written:
``mismatches.json`` counts the reasons, ``extract.json`` gets status
``stopped`` and the exit code is 3. Such a corpus is regenerated, not patched.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catan_engine import experiments as ex  # noqa: E402
from catan_engine import state_tokens as st  # noqa: E402
from catan_engine.headless import make_env  # noqa: E402
from catan_engine.rl import SCHEMA_VERSION, check_board_algorithm  # noqa: E402

EXTRACTOR_VERSION = 1
HORIZON_ROUNDS = 5
ARRAY_KEYS = ("tokens", "types", "mask", "slots", "flat", "keys", "won", "final_vp", "true_vp",
              "vp_gain5", "vp_gain5_censor")


class Mismatch(ValueError):
    """The re-walked game does not reproduce the stored replay or row."""


def _env_for(replay: dict):
    """As ``sequence_rows._env_for``, without its Builder feature-version check."""
    if replay.get("engine") not in (None, "python"):
        raise Mismatch("only python-engine replays can be re-walked")
    if replay.get("schema_version") not in (1, SCHEMA_VERSION):
        raise Mismatch(f"unsupported replay schema {replay.get('schema_version')!r}")
    try:
        check_board_algorithm(replay)
    except ValueError as error:
        raise Mismatch(str(error)) from None
    env = make_env(replay["scenario"], replay["players"], cities_knights=replay.get("cities_knights", False),
                   target_score=replay.get("target_score"), domestic_trade=replay.get("domestic_trade", True),
                   max_steps=replay["max_steps"], fast=True, turn_rule=replay.get("turn_rule", "paired"),
                   backend="python", board_seed=replay.get("board_seed"))
    env.reset(seed=replay["seed"])
    return env


def horizon_gain(keys: np.ndarray, true_vp: np.ndarray, players: int, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    """VP gained by each row's seat over the next HORIZON_ROUNDS rounds, with a censor code (see module doc)."""
    gain = np.full(len(keys), np.nan, dtype=np.float32)
    censor = np.full(len(keys), 1 if outcome == "completed" else 2, dtype=np.int8)
    step = HORIZON_ROUNDS * players
    for seat in range(players):
        rows = np.flatnonzero(keys[:, 1] == seat)  # already in turn order
        if len(rows) > step:
            now, later = rows[:-step], rows[step:]
            gain[now] = true_vp[later].astype(np.float32) - true_vp[now].astype(np.float32)
            censor[now] = 0
    return gain, censor


def walk_tokens(replay: dict, board_index: int) -> dict:
    """Re-walk one replay into token rows; raises ``Mismatch`` when it does not reproduce the stored fingerprint."""
    env = _env_for(replay)
    players = replay["players"]
    layout = None
    rows: dict[str, list] = {k: [] for k in ("tokens", "types", "mask", "slots", "flat", "keys", "true_vp")}
    seen: set[int] = set()

    def take_rows() -> None:
        nonlocal layout
        game = env.game
        seen.add(game.turn)
        for seat in range(players):
            view = env.observe(seat)["view"]
            if layout is None:
                layout = st.Layout.from_view(view)
            encoded = st.encode_view(view, layout)
            rows["tokens"].append(encoded.tokens)
            rows["types"].append(encoded.types)
            rows["mask"].append(encoded.mask)
            rows["slots"].append(encoded.slots)
            rows["flat"].append(encoded.flat)
            rows["keys"].append((game.turn, seat, env.steps, game.current_player, board_index))
            rows["true_vp"].append(game._score(seat, reveal_vp=True))

    def maybe_rows() -> None:
        if env.actor is not None and env.game.phase == "roll" and env.game.turn not in seen:
            take_rows()

    maybe_rows()
    for decision in replay["decisions"]:
        if env.actor is None:
            raise Mismatch("replay has decisions after the game ended")
        env.step(decision["player"], decision["action"])
        maybe_rows()
    if env.failed is not None:
        raise Mismatch(f"engine failed during the re-walk: {env.failed}")
    fingerprint = env.fingerprint()
    if fingerprint != replay["fingerprint"]:
        raise Mismatch("re-walked fingerprint differs from the stored replay")
    if not rows["keys"]:
        raise Mismatch("no turn-start rows")
    game = env.game
    outcome = "completed" if env.terminated else "truncated"
    winner = game.winner if env.terminated else None
    final_vp = [game._score(i, reveal_vp=True) for i in range(players)]
    keys = np.asarray(rows["keys"], dtype=np.int32)
    true_vp = np.asarray(rows["true_vp"], dtype=np.int16)
    gain, censor = horizon_gain(keys, true_vp, players, outcome)
    arrays = {"tokens": np.stack(rows["tokens"]).astype(np.float16), "types": np.stack(rows["types"]),
              "mask": np.stack(rows["mask"]), "slots": np.stack(rows["slots"]),
              "flat": np.stack(rows["flat"]).astype(np.float16), "keys": keys,
              "won": (keys[:, 1] == (-1 if winner is None else winner)).astype(np.float32),
              "final_vp": np.asarray([final_vp[s] for s in keys[:, 1]], dtype=np.int16), "true_vp": true_vp,
              "vp_gain5": gain, "vp_gain5_censor": censor}
    for name in ("tokens", "flat"):
        if not np.all(np.isfinite(arrays[name])):
            raise Mismatch(f"{name} overflows float16")
    return {"arrays": arrays, "layout": layout, "winner": winner, "final_vp": final_vp, "turns": game.turn,
            "outcome": outcome, "fingerprint": fingerprint}


def _walk_task(args: tuple) -> dict:
    """Worker: one stored game -> arrays + metadata, or the reason it failed."""
    row, directory = args
    meta = {"task_id": row["task_id"], "board_index": row["board_index"], "board_seed": row.get("board_seed"),
            "dice_index": row["dice_index"], "rotation": row["rotation"], "seed": row["seed"]}
    started = time.perf_counter()
    try:
        if row["outcome"] != "completed" or not row.get("replay_file"):
            raise Mismatch(f"stored outcome {row['outcome']!r} / replay file {row.get('replay_file')!r}")
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        result = walk_tokens(replay, int(row["board_index"]))
        if result["outcome"] != "completed":
            raise Mismatch("re-walk truncated but the stored game completed")
        if result["winner"] != row["winner"]:
            raise Mismatch("winner differs from the stored row")
        if result["final_vp"] != row["true_scores"]:
            raise Mismatch("true scores differ from the stored row")
        if result["turns"] != row["turns"]:
            raise Mismatch("turn count differs from the stored row")
    except Mismatch as error:
        return {**meta, "status": "mismatch", "reason": str(error)}
    except Exception as error:  # an unexpected failure also stops the corpus
        return {**meta, "status": "error", "reason": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-1200:]}
    layout = result.pop("layout")
    return {**meta, **result, "status": "completed", "seconds": round(time.perf_counter() - started, 3),
            "signature": list(map(lambda x: list(x) if isinstance(x, tuple) else x, layout.signature())),
            "flat_names": layout.flat_names, "slot_names": layout.slot_names,
            "slot_types": layout.slot_types}


def _write_chunk(path: Path, results: list[dict], identity: str) -> None:
    arrays = {key: np.concatenate([r["arrays"][key] for r in results]) for key in ARRAY_KEYS}
    offsets = np.cumsum([0] + [len(r["arrays"]["keys"]) for r in results]).astype(np.int64)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, offsets=offsets, **arrays)
    manifest = {"extractor_version": EXTRACTOR_VERSION, "encoder_version": st.ENCODER_VERSION,
                "experiment_identity": identity, "task_ids": [r["task_id"] for r in results],
                "games": [{k: v for k, v in r.items()
                           if k not in ("arrays", "flat_names", "slot_names", "slot_types", "signature")}
                          for r in results]}
    path.with_suffix(".json").write_text(json.dumps(manifest, sort_keys=True))
    os.replace(temporary, path)  # the chunk counts as finished only once its .npz exists


def extract(experiment_dir: Path, output_dir: Path, *, workers: int, chunk: int, limit: int | None) -> int:
    experiment_dir, output_dir = Path(experiment_dir), Path(output_dir)
    spec = json.loads((experiment_dir / "spec.json").read_text())
    name, identity, players = spec["name"], spec["identity"], spec["rules"]["players"]
    summary_path = output_dir / "extract.json"
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else None
    if previous and (previous["experiment"]["identity"] != identity or previous["chunk"] != chunk
                     or previous["extractor_version"] != EXTRACTOR_VERSION
                     or previous["encoder_version"] != st.ENCODER_VERSION or previous.get("limit") != limit):
        raise SystemExit(f"{output_dir} holds another extraction (experiment, chunk, limit or version); "
                         "use another output directory")
    rows = sorted(ex._read_rows(experiment_dir), key=lambda r: r["task_id"])
    if limit is not None:
        rows = rows[:limit]
    (output_dir / "tokens").mkdir(parents=True, exist_ok=True)
    groups = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    summary = {"spec": name, "experiment_dir": str(experiment_dir), "experiment": {"name": name, "identity": identity},
               "rules": spec["rules"], "players": players, "games": len(rows), "chunk": chunk, "limit": limit,
               "chunks": len(groups), "chunk_files": [f"chunk-{g[0]['task_id']}.npz" for g in groups],
               "extractor_version": EXTRACTOR_VERSION, "encoder_version": st.ENCODER_VERSION,
               "feature_width": st.FEATURE_WIDTH, "fields": st.FIELD_NAMES, "type_ids": st.TYPE_IDS,
               "horizon_rounds": HORIZON_ROUNDS}
    layout_path = output_dir / "layout.json"  # written with the first chunk, so a resumed run recovers it
    if layout_path.exists():
        summary.update(json.loads(layout_path.read_text()))
    extracted, new_games, seconds, started = 0, 0, 0.0, time.time()
    status = "completed"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, group in enumerate(groups):
            path = output_dir / "tokens" / summary["chunk_files"][number]
            if path.exists() and path.with_suffix(".json").exists():
                manifest = json.loads(path.with_suffix(".json").read_text())
                if (manifest["task_ids"] != [r["task_id"] for r in group]
                        or manifest["experiment_identity"] != identity
                        or manifest["extractor_version"] != EXTRACTOR_VERSION
                        or manifest["encoder_version"] != st.ENCODER_VERSION or "signature" not in summary):
                    raise SystemExit(f"{path} was written for other games, versions or without layout.json; "
                                     f"delete {output_dir} and rerun")
                extracted += len(manifest["games"])
                continue
            results = list(pool.map(_walk_task, [(row, str(experiment_dir)) for row in group]))
            failed = [r for r in results if r["status"] != "completed"]
            for r in results:
                if r["status"] != "completed":
                    continue
                if "signature" not in summary:
                    layout_meta = {"signature": r["signature"], "flat_names": r["flat_names"],
                                   "slot_names": r["slot_names"], "slot_types": r["slot_types"],
                                   "max_tokens": len(r["slot_types"])}
                    summary.update(layout_meta)
                    layout_path.write_text(json.dumps(layout_meta))
                elif r["signature"] != summary["signature"] or r["flat_names"] != summary["flat_names"]:
                    r.update(status="mismatch", reason="board layout differs from the corpus layout", arrays=None)
                    failed.append(r)
            if failed:
                status = "stopped"
                reasons = Counter(r["reason"] for r in failed)
                (output_dir / "mismatches.json").write_text(json.dumps(
                    {"chunk": path.name, "reasons": dict(reasons),
                     "games": [{k: v for k, v in r.items() if k in ("task_id", "status", "reason", "trace")}
                               for r in failed]}, indent=1))
                print(f"extract {name}: STOPPED at {path.name}: {len(failed)} of {len(results)} games failed: "
                      f"{dict(reasons)}", flush=True)
                break
            _write_chunk(path, results, identity)
            extracted += len(results)
            new_games += len(results)
            seconds += sum(r["seconds"] for r in results)
            elapsed = time.time() - started
            remaining = len(rows) - extracted
            eta = elapsed / new_games * remaining / 3600
            print(f"extract {name}: chunk {path.name} ({extracted}/{len(rows)} games, "
                  f"{seconds / new_games:.2f} s/game per worker, {elapsed / new_games:.2f} wall-s/game, "
                  f"elapsed {elapsed / 60:.1f} min, eta {eta:.1f} h)", flush=True)
    summary.update(status=status, extracted=extracted, wall_seconds=round(time.time() - started, 1))
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if status == "completed" else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None, help="only the first N games by task id (smoke)")
    args = parser.parse_args(argv)
    return extract(args.experiment_dir, args.output_dir, workers=args.workers, chunk=args.chunk, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
