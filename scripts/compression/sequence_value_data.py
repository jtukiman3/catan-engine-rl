"""Chunked row storage for the sequence value experiment: extract, split, load."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from catan_engine import experiments as ex  # noqa: E402
from catan_engine import sequence_rows as sr  # noqa: E402
from catan_engine.builder_features import FEATURE_VERSION  # noqa: E402

SPLITS = ("train", "val", "test")
TEST_ONLY_SPECS = ("seqval-bwr",)


def split_of(spec_name: str, board_index: int) -> str:
    if spec_name in TEST_ONLY_SPECS:
        return "test"
    return {8: "val", 9: "test"}.get(board_index % 10, "train")


@dataclass
class Dataset:
    names: list[str]                 # 56 feature names
    features: np.ndarray             # [rows, 56] float32
    keys: np.ndarray                 # [rows, 4] int32 turn, seat, step, current_player
    game_id: np.ndarray              # [rows] int32 index into games
    won: np.ndarray                  # [rows] float32 1.0 if this row's seat won
    production: np.ndarray           # [rows, 5] int16
    losses: np.ndarray               # [rows] int16
    games: list[dict]                # per game: spec, task_id, board_index, rotation, split, winner, final_vp, ...
    players: int


def _walk_task(args: tuple) -> dict:
    """Worker: one stored game -> arrays + metadata, or a reason it was dropped."""
    row, directory, spec_name = args
    meta = {"task_id": row["task_id"], "spec": spec_name, "board_index": row["board_index"],
            "rotation": row["rotation"], "dice_index": row["dice_index"], "seats": row["seats"],
            "policy_hashes": row["policy_hashes"], "split": split_of(spec_name, row["board_index"])}
    if row["outcome"] != "completed" or not row.get("replay_file"):
        return {**meta, "status": row["outcome"] if row["outcome"] != "completed" else "error",
                "reason": None if row["outcome"] != "completed" else "no replay file", "arrays": None}
    try:
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        rows = sr.walk_replay(replay, expected_fingerprint=replay["fingerprint"])
    except sr.ReplayMismatch as error:
        return {**meta, "status": "mismatch", "reason": str(error), "arrays": None}
    except Exception as error:  # a broken replay drops one game, never the chunk
        return {**meta, "status": "error", "reason": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-800:], "arrays": None}
    if rows.outcome != "completed" or rows.winner != row["winner"] or rows.final_vp != row["true_scores"]:
        return {**meta, "status": "mismatch", "reason": "labels differ from the stored row", "arrays": None}
    if len(rows.features) == 0:
        return {**meta, "status": "error", "reason": "no turn-start rows", "arrays": None}
    return {**meta, "status": "completed", "winner": rows.winner, "final_vp": rows.final_vp, "turns": rows.turns,
            "fingerprint": rows.fingerprint, "names": rows.names,
            "arrays": {"features": rows.features, "keys": rows.keys, "production": rows.production,
                       "losses": rows.losses, "hands": rows.hands, "development": rows.development,
                       "true_vp": rows.true_vp}}


def _empty_arrays(players: int) -> dict[str, np.ndarray]:
    return {"features": np.zeros((0, len(sr.SNAPSHOT_FEATURES)), np.float32), "keys": np.zeros((0, 4), np.int32),
            "production": np.zeros((0, 5), np.int16), "losses": np.zeros((0,), np.int16),
            "hands": np.zeros((0, players, 5), np.int16), "development": np.zeros((0, players, 5), np.int16),
            "true_vp": np.zeros((0, players), np.int16)}


def _write_chunk(path: Path, results: list[dict], players: int, identity: str | None) -> None:
    kept = [r for r in results if r["arrays"] is not None]
    empty = _empty_arrays(players)
    arrays = {key: (np.concatenate([r["arrays"][key] for r in kept]) if kept else empty[key]) for key in empty}
    offsets = np.cumsum([0] + [len(r["arrays"]["features"]) for r in kept]).astype(np.int64)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, offsets=offsets, **arrays)
    manifest = {"extractor_version": sr.EXTRACTOR_VERSION, "feature_version": FEATURE_VERSION,
                "experiment_identity": identity,
                "names": kept[0]["names"] if kept else list(sr.SNAPSHOT_FEATURES),
                "task_ids": [r["task_id"] for r in results],
                "games": [{k: v for k, v in r.items() if k not in ("arrays", "names", "trace")} for r in kept],
                "dropped": [{k: v for k, v in r.items() if k != "arrays"} for r in results if r["arrays"] is None]}
    path.with_suffix(".json").write_text(json.dumps(manifest, sort_keys=True))
    os.replace(temporary, path)  # the chunk counts as finished only once its .npz exists


def extract_experiment(experiment_dir: Path, output_dir: Path, *, workers: int, chunk: int = 50) -> dict:
    """Re-walk every completed game of one experiment into ``output_dir/rows``; resumable by chunk.

    The output directory is bound to one experiment (its stored ``identity``):
    chunks written for another experiment, another chunk size or another
    extractor version are refused rather than reused.
    """
    experiment_dir, output_dir = Path(experiment_dir), Path(output_dir)
    spec = json.loads((experiment_dir / "spec.json").read_text())
    spec_name, players, identity = spec["name"], spec["rules"]["players"], spec.get("identity")
    summary_path = output_dir / "extract.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous.get("experiment", {}).get("identity") != identity:
            raise ValueError(f"{output_dir} holds rows of another experiment (identity "
                             f"{previous.get('experiment', {}).get('identity')}); use another output directory")
    rows = sorted(ex._read_rows(experiment_dir), key=lambda r: r["task_id"])
    (output_dir / "rows").mkdir(parents=True, exist_ok=True)
    written, outcomes, chunk_files = 0, {}, []
    groups = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in groups:
            path = output_dir / "rows" / f"chunk-{group[0]['task_id']}.npz"
            chunk_files.append(path.name)
            if path.exists() and path.with_suffix(".json").exists():
                manifest = json.loads(path.with_suffix(".json").read_text())
                expected = [row["task_id"] for row in group]
                if (manifest.get("task_ids") != expected or manifest["extractor_version"] != sr.EXTRACTOR_VERSION
                        or manifest.get("experiment_identity") != identity):
                    raise ValueError(f"{path} was written for other games, another experiment identity or another "
                                     f"extractor version; delete {output_dir / 'rows'} or rerun with the same --chunk")
                outcomes["completed"] = outcomes.get("completed", 0) + len(manifest["games"])
                for d in manifest["dropped"]:
                    outcomes[d["status"]] = outcomes.get(d["status"], 0) + 1
                continue
            results = list(pool.map(_walk_task, [(row, str(experiment_dir), spec_name) for row in group]))
            _write_chunk(path, results, players, identity)
            written += 1
            for r in results:
                outcomes[r["status"]] = outcomes.get(r["status"], 0) + 1
            print(f"extract {spec_name}: chunk {path.name} ({len(results)} games)", flush=True)
    summary = {"spec": spec_name, "experiment_dir": str(experiment_dir),
               "experiment": {"name": spec_name, "identity": identity}, "games": len(rows),
               "extracted": outcomes.get("completed", 0), "outcomes": outcomes, "chunks_written": written,
               "chunks": len(groups), "chunk": chunk, "chunk_files": chunk_files,
               "extractor_version": sr.EXTRACTOR_VERSION, "feature_version": FEATURE_VERSION, "players": players}
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary


def _chunks(output_dir: Path) -> list[tuple[Path, dict]]:
    """The chunks ``extract.json`` lists, in order, checked for one extractor version, identity and feature list.

    A chunk file the summary does not list (left by an earlier extraction) is an error, never silently loaded.
    """
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "extract.json").read_text())
    listed = summary.get("chunk_files")
    if listed is None:
        raise ValueError(f"{output_dir / 'extract.json'} predates chunk listing; re-extract")
    present = {path.name for path in (output_dir / "rows").glob("chunk-*.npz")}
    orphans = sorted(present - set(listed))
    if orphans:
        raise ValueError(f"{output_dir / 'rows'} holds chunks that extract.json does not list: {', '.join(orphans)}")
    identity = summary.get("experiment", {}).get("identity")
    names, out = None, []
    for name in listed:
        path = output_dir / "rows" / name
        if not path.exists() or not path.with_suffix(".json").exists():
            raise ValueError(f"{path} is listed by extract.json but missing; re-extract")
        manifest = json.loads(path.with_suffix(".json").read_text())
        if manifest["extractor_version"] != sr.EXTRACTOR_VERSION:
            raise ValueError(f"{path}: extractor version {manifest['extractor_version']} is not {sr.EXTRACTOR_VERSION}")
        if manifest.get("experiment_identity") != identity:
            raise ValueError(f"{path}: written for another experiment than extract.json describes")
        if names is None:
            names = manifest["names"]
        elif manifest["names"] != names:
            raise ValueError(f"{path}: feature names differ from the first chunk")
        out.append((path, manifest))
    return out


def load_games(output_dir: Path, splits: tuple[str, ...] | None = None) -> list[dict]:
    """Per-game metadata of every extracted game (no arrays), in ``load_rows`` order."""
    return [game for _, manifest in _chunks(output_dir) for game in manifest["games"]
            if splits is None or game["split"] in splits]


def load_rows(output_dir: Path, splits: tuple[str, ...] | None = None) -> Dataset:
    """Every chunk under ``output_dir/rows`` as one in-memory dataset (label arrays other than won are not loaded).

    ``splits`` keeps only games of those splits; game ids are indices into the returned ``games``.
    """
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "extract.json").read_text())
    features, keys, production, losses, game_id, won, games, names = [], [], [], [], [], [], [], None
    for path, manifest in _chunks(output_dir):
        names = names or manifest["names"]
        with np.load(path) as data:
            offsets = data["offsets"]
            chunk_features, chunk_keys = data["features"], data["keys"]
            chunk_production, chunk_losses = data["production"], data["losses"]
            for g, game in enumerate(manifest["games"]):
                if splits is not None and game["split"] not in splits:
                    continue
                lo, hi = int(offsets[g]), int(offsets[g + 1])
                index = len(games)
                games.append(game)
                features.append(chunk_features[lo:hi])
                keys.append(chunk_keys[lo:hi])
                production.append(chunk_production[lo:hi])
                losses.append(chunk_losses[lo:hi])
                game_id.append(np.full(hi - lo, index, dtype=np.int32))
                won.append((chunk_keys[lo:hi, 1] == game["winner"]).astype(np.float32))

    def cat(parts, shape, dtype):
        return np.concatenate(parts) if parts else np.zeros((0,) + shape, dtype=dtype)

    return Dataset(names=names or list(sr.SNAPSHOT_FEATURES), features=cat(features, (56,), np.float32),
                   keys=cat(keys, (4,), np.int32), game_id=cat(game_id, (), np.int32), won=cat(won, (), np.float32),
                   production=cat(production, (5,), np.int16), losses=cat(losses, (), np.int16),
                   games=games, players=summary["players"])


# ---------- trajectory features (rung 1): causal, per (game, seat) ----------

LAGGED = ("vp", "vp_margin", "income_margin", "income_total", "hand_size", "route_length", "knights",
          "development_cards")
TRAJECTORY_FEATURES = (("round", "round_frac") + tuple(f"{name}_d1" for name in LAGGED)
                       + tuple(f"{name}_d5" for name in LAGGED) + ("production_5", "losses_5"))
MAX_ROUNDS = 30.0


def sequences(data: Dataset) -> list[tuple[int, int, np.ndarray]]:
    """Row indices per (game, seat), ordered by turn; one entry per seat that has rows."""
    if len(data.game_id) == 0:
        return []
    order = np.lexsort((data.keys[:, 0], data.keys[:, 1], data.game_id))
    out, start = [], 0
    g, s = data.game_id[order], data.keys[order, 1]
    boundaries = np.flatnonzero((g[1:] != g[:-1]) | (s[1:] != s[:-1])) + 1
    for end in list(boundaries) + [len(order)]:
        idx = order[start:end]
        out.append((int(g[start]), int(s[start]), idx))
        start = end
    return out


def trajectory_features(data: Dataset) -> np.ndarray:
    """Causal per-seat trajectory features; lags are rounds (``players`` turns = ``players`` rows of one seat).

    Deltas are 0 where the lagged row does not exist; the 5-round production
    and loss windows sum only the rows that exist (the current row included).
    """
    n, players = len(data.features), data.players
    out = np.zeros((n, len(TRAJECTORY_FEATURES)), dtype=np.float32)
    col = {name: i for i, name in enumerate(TRAJECTORY_FEATURES)}
    lag1, lag5 = players, 5 * players
    rounds = (data.keys[:, 0] // players).astype(np.float32)
    out[:, col["round"]] = rounds
    out[:, col["round_frac"]] = np.minimum(rounds / MAX_ROUNDS, 1.0)
    lagged_cols = [data.names.index(name) for name in LAGGED]
    d1_cols = [col[name + "_d1"] for name in LAGGED]
    d5_cols = [col[name + "_d5"] for name in LAGGED]
    for _, _, idx in sequences(data):
        values = data.features[idx][:, lagged_cols]
        for lag, columns in ((lag1, d1_cols), (lag5, d5_cols)):
            delta = np.zeros_like(values)
            if len(idx) > lag:
                delta[lag:] = values[lag:] - values[:-lag]
            out[np.ix_(idx, columns)] = delta
        prod = np.concatenate([[0.0], np.cumsum(data.production[idx].sum(axis=1), dtype=np.float64)])
        loss = np.concatenate([[0.0], np.cumsum(data.losses[idx], dtype=np.float64)])
        t = np.arange(1, len(idx) + 1)
        lo = np.maximum(t - lag5, 0)
        out[idx, col["production_5"]] = prod[t] - prod[lo]
        out[idx, col["losses_5"]] = loss[t] - loss[lo]
    return out
