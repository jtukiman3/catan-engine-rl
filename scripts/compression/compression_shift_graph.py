#!/usr/bin/env python3
"""State-compression milestone R5: robustness of compression under SHIFT (opponents, then game mode).

The graph model's unique claim is that one model applies to any board / mode, where a flat vector
cannot. R5 tests it, and whether compression (bottleneck / depth / PLS) degrades less under shift.

R5a, opponent shift (Base, 3p): every arm is trained on all bbb train turn-start rows (Builder
self-play) and scored on the UNSEEN bwr panel (Builder + weighted-random + uniform-random seats, A38's
``seqval-bwr``; never used for training). g_full = the converged G1 models (seed 0; seed 1 reported as
``g_full_s1``); g_bneck2 / g_b56_bneck2 / g_depth1 are part 2's variants (fitter ``rb.ARMS``) trained
here to convergence like G1 (``R5A_TRAIN``: up to 2900 steps x 256 = 1 epoch, cosine, best val state,
early stop after 5 checks without gain; part 2's 450 x 64 budget was ~4% of that); flat arms
pls_d2 / logit_56 / raw_flat are part 1's fitters on its cached rows; plus a constant. Log loss is game-weighted on a
per-game row subsample (bbb: part 2's 12 test rows per game; bwr: 24 rows per game, fixed by task id),
degradation = bwr - bbb, CIs by independent board bootstraps of the two panels. bwr rows are the
same turn-start rows as the bbb graph store (``extract_state_graphs`` method); every bwr row is
aligned by key (turn, seat, step, current player) and label with A38's Builder-56 rows, and the bwr
token layout (flat names) must equal the bbb one, so flat arms read the same columns.

R5b, cross-mode transfer (graph only): ≤ 800 games per mode (board index < 800, one game per board;
split by board % 10: 8 val, 9 test, else train = 640 train games) of ip-ck-builder,
ip-seafarers-builder and ip-combined-builder (4 players, Builder self-play). (i) Zero-shot: the
R5a Base-trained g_full / g_bneck2 / g_depth1 on each mode's test rows, as is and with a
1-parameter intercept recalibration fitted on the mode's train rows (a 4-player game has base rate
1/4, not 1/3). (ii) Learning curve: from scratch vs fine-tuned from the Base weights at n in
{25, 100, 400, 640} train games x 2 seeds (same games and batch order for both), equal fixed budget
per fit. Constant and own-VP logistic baselines per mode. Readout attention split by node category
(land / sea hexes, empty / building / knight vertices, empty / road / ship edges, players, global).

Zero-shot transfer is well defined because NOTHING the Base model never saw can move its output:

- no new node types or relations exist: sea hexes are hex nodes with terrain 'sea', knights are vertex
  occupancy kind 4, ships edge kind 2; the topology (node lists, edges) is swapped in as buffers, and
  every weight is shared per node type / relation, so any graph size works;
- dense input columns that were constant on ALL Base train rows (knight level, walls, metropolis track,
  pirate / merchant marks, gold pips, C&K / Seafarers player and global fields, ...) get their input
  weight column set to 0;
- categorical values never seen on Base train rows (terrain sea / gold, vertex kind metropolis /
  knight, edge kind ship, relative owner r3, ...) get a zero embedding row, AND their numeric copy of
  the column is masked to 0 (= the Base mean) by ``CatMask``, so the value enters through nothing;
- for fine-tuning these parameters start at 0 and are trained; the unseen numeric columns are then
  standardised with the mode's train statistics (irrelevant zero-shot since their weights are 0).

Base-varying columns that take values outside the Base range (e.g. 0 land sides on a sea edge) are
extrapolated linearly; that is part of what zero-shot measures.

Converged R3 (``r3conv``): part 2's R3 (board-bootstrap retrains of one fixed 800-game bbb subset; pick
stability, sd, p5 and tails on the 100-position eval bank) for g_full, g_bneck2, g_depth1,
g_b56_bneck2 and matched pls_d2 / logit_56, with every graph fit trained to val early stopping
(``R3_TRAIN``: up to 1500 x 256 ≈ 2 epochs of the subset). ``ct.train_torch`` is replaced in-process by
``train_patient`` (same loop + early stopping) so part 2's fitter is used unchanged.

Stages (``chain.sh`` runs them in this order; every stage writes its own outputs, ``report`` assembles
whatever exists into REPORT.md + report.json):

    extract --corpus bwr|ck|seafarers|combined --out ../r5
    r5a --out ../r5          # trains + saves the Base models (models/*.pt, models/base_seen.json)
    r5b --out ../r5 [--deadline EPOCH]
    r3conv --out ../r5 [--deadline EPOCH]    # part 2's R3, converged graph fits -> r3-converged/
    report --out ../r5

Memory: graph stores only (small ints, ragged occupancy); no flat / token caches for the modes. bwr's
flat rows are kept only for its 24 selected rows per game (float16).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from argparse import Namespace  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_graph as cg  # noqa: E402
import compression_robustness as rb  # noqa: E402
import compression_robustness_graph as cgr  # noqa: E402
import compression_tokens as ct  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402

SEED = rb.SEED
WORK = ROOT.parent
CATAN_WORK = WORK.parent
IP = CATAN_WORK / "initial-placement-20261017" / "runs" / "full"
CORPORA = {"bwr": CATAN_WORK / "experiments" / "seqval-bwr", "ck": IP / "ip-ck-builder",
           "seafarers": IP / "ip-seafarers-builder", "combined": IP / "ip-combined-builder"}
MODES = ("ck", "seafarers", "combined")
BWR_B56 = CATAN_WORK / "sequence-value-20261008" / "seqval-bwr"
SPLITS = ("train", "val", "test")
R5A_GRAPH = ("g_bneck2", "g_b56_bneck2", "g_depth1")   # trained here to convergence; g_full = the G1 models
G1_SEEDS = ("g_full", "g_full_s1")                         # G1 graph-s0.pt / graph-s1.pt
R5A_FLAT = ("pls_d2", "logit_56", "raw_flat")
R5A_PAIRS = (("g_bneck2", "g_full"), ("g_depth1", "g_full"), ("g_b56_bneck2", "g_full"), ("g_full_s1", "g_full"),
             ("pls_d2", "g_full"), ("pls_d2", "g_b56_bneck2"), ("pls_d2", "logit_56"), ("logit_56", "raw_flat"),
             ("pls_d2", "raw_flat"))
# converged training budgets (G1: 2888 steps x 256 = 1 epoch of bbb train, cosine, best val state)
R5A_TRAIN = {"steps": 2900, "batch": 256, "lr": 1e-3, "evals": 14, "patience": 5}
R3_TRAIN = {"steps": 1500, "batch": 256, "lr": 1e-3, "evals": 15, "patience": 5}   # ~2 epochs of the 800-game subset
R5B_TRAIN = {"steps": 600, "batch": 256, "lr": 1e-3, "evals": 12, "patience": 4}
R5B_ARMS = ("g_full", "g_bneck2", "g_depth1")
R5B_NS = (25, 100, 400, 640)
N_PRIORITY = (640, 100, 25, 400)          # order fits are launched in (a partial run still has a curve)
INITS = ("scratch", "finetune")
R3_ARMS = ("g_full", "g_bneck2", "g_depth1", "g_b56_bneck2", "pls_d2", "logit_56")
R3_PAIRS = (("g_bneck2", "g_full"), ("g_depth1", "g_full"), ("g_b56_bneck2", "g_full"), ("pls_d2", "g_full"),
            ("pls_d2", "g_b56_bneck2"), ("pls_d2", "logit_56"))
BWR_PER_GAME = 24
MODE_TEST_PER_GAME, MODE_VAL_PER_GAME, MODE_CAL_PER_GAME = 24, 8, 8
MAX_BOARDS = 800


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clean(x):
    """JSON-safe: NaN / inf -> None, numpy -> python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=1, allow_nan=False))
    os.replace(tmp, path)


def split_of_board(board) -> np.ndarray:
    """0 train, 1 val (board % 10 == 8), 2 test (board % 10 == 9): the bbb / M1c rule."""
    board = np.asarray(board)
    return np.where(board % 10 == 8, 1, np.where(board % 10 == 9, 2, 0))


def select_rows(n: int, k: int, task_id: str) -> np.ndarray:
    """Fixed per-game subsample (positions 0..n-1, sorted), seeded by the task id only."""
    rng = np.random.default_rng([SEED, 61, zlib.crc32(task_id.encode())])
    return np.sort(rng.permutation(n)[:k])


def seat_kind(policy: str) -> str:
    p = policy.lower()
    for kind in ("builder", "weighted", "random"):
        if kind in p:
            return kind
    return "other"


# ====================================================================== extraction

def walk_game(replay: dict, board_index: int, *, flat: bool = False) -> dict:
    """Turn-start rows (every seat, seats in order) of one replay as graphs, like ``extract_state_graphs``.

    A game whose STATIC graph part changes (C&K Inventor swaps number tokens) gets a new static block at
    each change; ``blocks`` [rows] numbers them within the game. ``flat`` also returns token-flat rows.
    """
    import extract_state_tokens as est
    from catan_engine import state_tokens as st
    env = est._env_for(replay)
    players = replay["players"]
    state = {"top": None, "layout": None, "prev": None, "block": -1}
    graphs, blocks, keys, flats, seen = [], [], [], [], set()

    def maybe_rows() -> None:
        game = env.game
        if env.actor is None or game.phase != "roll" or game.turn in seen:
            return
        seen.add(game.turn)
        for seat in range(players):
            view = env.observe(seat)["view"]
            if state["top"] is None:
                state["top"] = sg.Topology.from_view(view)
            g = sg.encode_graph(view, state["top"])
            prev = state["prev"]
            if prev is None or not all(np.array_equal(prev[t], g.static[t]) for t in sg.STATIC_FIELDS):
                state["block"] += 1
                state["prev"] = g.static
            graphs.append(g)
            blocks.append(state["block"])
            keys.append((game.turn, seat, env.steps, game.current_player, board_index))
            if flat:
                if state["layout"] is None:
                    state["layout"] = st.Layout.from_view(view)
                flats.append(st.encode_view(view, state["layout"]).flat.astype(np.float16))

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
    table = sg.GraphTable.from_graphs(graphs, np.asarray(blocks, np.int64))
    out = {"table": table.a, "keys": keys,
           "won": (keys[:, 1] == (-1 if winner is None else winner)).astype(np.int8),
           "winner": winner, "final_vp": [game._score(i, reveal_vp=True) for i in range(players)],
           "turns": game.turn, "terminated": bool(env.terminated), "blocks": int(state["block"] + 1),
           "topology": state["top"].to_dict()}
    if flat:
        out["flat"] = np.stack(flats)
        out["flat_names"] = list(state["layout"].flat_names)
    return out


def _extract_task(args: tuple) -> dict:
    row, directory, corpus = args
    meta = {"task_id": row["task_id"], "board_index": int(row["board_index"]), "seats": row.get("seats"),
            "rotation": row.get("rotation")}
    started = time.perf_counter()
    try:
        if row["outcome"] != "completed" or not row.get("replay_file"):
            raise ValueError(f"stored outcome {row['outcome']!r}")
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        res = walk_game(replay, meta["board_index"], flat=corpus == "bwr")
        if not res["terminated"] or res["winner"] != row["winner"]:
            raise ValueError("winner / outcome differs from the stored row")
        if res["final_vp"] != row["true_scores"] or res["turns"] != row["turns"]:
            raise ValueError("scores or turns differ from the stored row")
    except Exception as error:  # noqa: BLE001 - a failed game is dropped and recorded
        return {**meta, "status": "failed", "reason": f"{type(error).__name__}: {error}"}
    if corpus == "bwr":
        sel = select_rows(len(res["keys"]), BWR_PER_GAME, meta["task_id"])
        res["sel"] = sel
        res["flat"] = res["flat"][sel]
    return {**meta, **res, "status": "completed", "seconds": round(time.perf_counter() - started, 3)}


ROW_KEYS = ("task_id", "board_index", "outcome", "replay_file", "winner", "true_scores", "turns", "seats", "rotation")


def read_rows_slim(directory: Path) -> list[dict]:
    """Finished experiment rows with only the fields extraction needs (the full rows carry large stats
    blocks: 8000 C&K rows took 2.2 GB as dicts)."""
    directory = Path(directory)
    if (directory / "games.partial.jsonl").exists():
        raise SystemExit(f"{directory}: has a partial file (run not finished)")
    rows = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        for line in stream:
            if line.strip():
                r = json.loads(line)
                rows.append({k: r.get(k) for k in ROW_KEYS})
    return rows


def corpus_rows(corpus: str, directory: Path, limit: int | None) -> list[dict]:
    rows = sorted(read_rows_slim(directory), key=lambda r: r["task_id"])
    if corpus != "bwr":
        rows = [r for r in rows if int(r["board_index"]) < MAX_BOARDS]
        boards = [int(r["board_index"]) for r in rows]
        if len(set(boards)) != len(boards):
            raise SystemExit(f"{corpus}: more than one game per board; splits by board need one")
    if limit is not None:  # smoke: a few games of every split
        by = {s: [r for r in rows if split_of_board(int(r["board_index"])) == i] for i, s in enumerate(SPLITS)}
        rows = sorted(sum((v[:max(1, limit // 3)] for v in by.values()), []), key=lambda r: r["task_id"])
    return rows


def join_b56(results: list[dict], b56_rows) -> tuple[list[np.ndarray], int]:
    """Builder-56 of each game's selected rows from A38's rows (``sequence_value_data.Dataset``).

    Every row of every game must match by key (turn, seat, step, current player) and label, or this raises.
    Returns per game [len(sel), 56] float32 and the number of rows checked.
    """
    starts = np.flatnonzero(np.r_[True, b56_rows.game_id[1:] != b56_rows.game_id[:-1]])
    ends = np.r_[starts[1:], len(b56_rows.game_id)]
    by_task = {b56_rows.games[b56_rows.game_id[lo]]["task_id"]: (int(lo), int(hi)) for lo, hi in zip(starts, ends)}
    out, checked = [], 0
    for r in results:
        if r["task_id"] not in by_task:
            raise ValueError(f"{r['task_id']}: no Builder-56 rows")
        lo, hi = by_task[r["task_id"]]
        if hi - lo != len(r["keys"]) or not np.array_equal(b56_rows.keys[lo:hi], r["keys"][:, :4]):
            raise ValueError(f"{r['task_id']}: graph rows do not align with Builder-56 rows by key")
        if not np.array_equal(b56_rows.won[lo:hi].astype(np.int8), r["won"].astype(np.int8)):
            raise ValueError(f"{r['task_id']}: labels differ between the graph and Builder-56 rows")
        out.append(np.asarray(b56_rows.features[lo:hi][r["sel"]], np.float32))
        checked += hi - lo
    return out, checked


def stage_extract(args, log) -> None:
    corpus = args.corpus
    directory = CORPORA[corpus]
    out = args.out / "data" / corpus
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists() and (out / "store.npz").exists():
        meta = json.loads((out / "meta.json").read_text())
        if meta.get("limit") == args.limit:
            log(f"extract {corpus}: already done ({meta['games_kept']} games), skipped")
            return
    spec = json.loads((directory / "spec.json").read_text())
    rows = corpus_rows(corpus, directory, args.limit)
    log(f"extract {corpus}: {len(rows)} games from {directory} on {args.workers} workers")
    t0 = time.time()
    results, failed = [], []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(_extract_task, [(row, str(directory), corpus) for row in rows], chunksize=2), 1):
            (results if r["status"] == "completed" else failed).append(r)
            if k % 50 == 0 or k == len(rows):
                log(f"  {corpus}: {k}/{len(rows)} games ({len(failed)} failed), {time.time() - t0:.0f}s, "
                    f"rss {rss_mb():.0f} MB")
    if failed:
        log(f"  {corpus}: {len(failed)} games dropped, e.g. {failed[0]['reason']}")
    if len(failed) > max(2, 0.02 * len(rows)):
        raise SystemExit(f"{corpus}: {len(failed)} of {len(rows)} games failed; not writing a store")
    sig = results[0]["topology"]
    for r in results:
        if r["topology"] != sig:
            raise SystemExit(f"{corpus}: {r['task_id']} has another topology")
    arrays = sg.concat_arrays([r["table"] for r in results])
    row_game = np.concatenate([np.full(len(r["keys"]), i, np.int32) for i, r in enumerate(results)])
    store = {**arrays, "keys": np.concatenate([r["keys"] for r in results]),
             "won": np.concatenate([r["won"] for r in results]), "row_game": row_game}
    meta = {"corpus": corpus, "directory": str(directory), "rules": spec["rules"], "limit": args.limit,
            "games_requested": len(rows), "games_kept": len(results),
            "failed": [{"task_id": f["task_id"], "reason": f["reason"]} for f in failed],
            "topology": sig, "graph_version": sg.GRAPH_VERSION, "dense_fields": sg.DENSE_FIELDS,
            "static_blocks": int(sum(r["blocks"] for r in results)),
            "games_with_static_change": int(sum(r["blocks"] > 1 for r in results)),
            "games": [{"task_id": r["task_id"], "board_index": r["board_index"], "winner": r["winner"],
                       "turns": r["turns"], "rows": int(len(r["keys"])), "seats": r["seats"],
                       "rotation": r["rotation"]} for r in results]}
    if corpus == "bwr":
        import sequence_value_data as svd
        names = results[0]["flat_names"]
        if any(r["flat_names"] != names for r in results):
            raise SystemExit("bwr: flat layout differs between games")
        m1c_meta = json.loads((args.m1c / "cache" / "meta.json").read_text())
        if names != m1c_meta["flat_names"]:
            raise SystemExit("bwr flat layout differs from the bbb (M1c) layout")
        b56, checked = join_b56(results, svd.load_rows(BWR_B56))
        offsets = np.cumsum([0] + [len(r["keys"]) for r in results])
        store["sel"] = np.concatenate([offsets[i] + r["sel"] for i, r in enumerate(results)]).astype(np.int64)
        store["flat_sel"] = np.concatenate([r["flat"] for r in results]).astype(np.float16)
        store["b56_sel"] = np.concatenate(b56)
        meta["b56_rows_checked"] = checked
        meta["flat_layout_equals_bbb"] = True
        log(f"  bwr: Builder-56 aligned by key and label on all {checked} rows; flat layout equals bbb's")
    tmp = out / "store.tmp.npz"
    np.savez(tmp, **store)
    os.replace(tmp, out / "store.npz")
    meta["rows"] = int(len(row_game))
    meta["store_mb"] = float(sum(v.nbytes for v in store.values()) / 2**20)
    meta["wall_seconds"] = round(time.time() - t0, 1)
    dump(out / "meta.json", meta)
    log(f"extract {corpus}: {len(results)} games, {meta['rows']} rows, {meta['store_mb']:.0f} MB, "
        f"{meta['games_with_static_change']} games with a static change, {meta['wall_seconds']:.0f}s, "
        f"rss {rss_mb():.0f} MB")


class Corpus:
    """A stored corpus (``extract``): graph table, keys / labels, game index per row, board splits."""

    def __init__(self, directory: Path):
        directory = Path(directory)
        self.meta = json.loads((directory / "meta.json").read_text())
        if self.meta["dense_fields"] != {k: list(v) for k, v in sg.DENSE_FIELDS.items()}:
            raise SystemExit(f"{directory}: stored for another graph encoding")
        with np.load(directory / "store.npz") as z:
            data = {k: z[k] for k in z.files}
        self.topology = sg.Topology.from_dict(self.meta["topology"])
        self.table = sg.GraphTable(self.topology, {k: data[k] for k in sg.GraphTable.ARRAYS})
        self.keys, self.won, self.row_game = data["keys"], data["won"].astype(np.float64), data["row_game"]
        self.games = self.meta["games"]
        self.board = np.asarray([g["board_index"] for g in self.games])
        self.split_game = split_of_board(self.board)
        self.players = int(self.meta["rules"]["players"])
        self.sel = data.get("sel")
        self.flat_sel = data.get("flat_sel")
        self.b56_sel = data.get("b56_sel")

    @property
    def n_games(self) -> int:
        return len(self.games)

    def games_of(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split_game == SPLITS.index(split))

    def rows_of(self, games) -> np.ndarray:
        return np.flatnonzero(np.isin(self.row_game, np.asarray(games)))

    def subsample(self, split: str, per_game: int, salt: int) -> np.ndarray:
        rows = self.rows_of(self.games_of(split))
        return rows[cgr.per_game_subsample(rows, self.row_game[rows], per_game, np.random.default_rng([SEED, salt]))]


# ====================================================================== models: predict, transfer

def predict_logits(torch, model, table: sg.GraphTable, rows: np.ndarray, b56=None, *, chunk: int = 256,
                   want_att: bool = False):
    out, atts = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), chunk):
            b = None if b56 is None else np.asarray(b56[i:i + chunk], np.float32)
            z, att = model(table.assemble(rows[i:i + chunk]), b)
            out.append(z.double().numpy())
            if want_att:
                atts.append(att.numpy().astype(np.float32))
    z = np.concatenate(out) if out else np.zeros(0)
    return (z, np.concatenate(atts) if atts else np.zeros((0, table.topology.nodes), np.float32)) if want_att else z


def base_seen(table: sg.GraphTable, rows: np.ndarray, block: int = 20_000) -> dict:
    """What the Base model saw on its train rows: per type, which dense columns vary, and which values of
    every categorical column occur."""
    lo = {t: None for t in sg.NODE_TYPES}
    hi = {t: None for t in sg.NODE_TYPES}
    cats = {t: {c: set() for c in sg.CATEGORICAL[t]} for t in sg.NODE_TYPES}
    for start in range(0, len(rows), block):
        d = table.assemble(rows[start:start + block])
        for t, x in d.items():
            flat = x.reshape(-1, x.shape[-1])
            mn, mx = flat.min(0), flat.max(0)
            lo[t] = mn if lo[t] is None else np.minimum(lo[t], mn)
            hi[t] = mx if hi[t] is None else np.maximum(hi[t], mx)
            for c in sg.CATEGORICAL[t]:
                cats[t][c].update(np.unique(flat[:, sg.DENSE_FIELDS[t].index(c)]).tolist())
    return {"numeric": {t: (hi[t] > lo[t]).tolist() for t in sg.NODE_TYPES},
            "categorical": {t: {c: sorted(int(v) for v in vals) for c, vals in cats[t].items()} for t in sg.NODE_TYPES},
            "rows": int(len(rows))}


def set_topology(torch, base, topology: sg.Topology) -> None:
    """Point a ``cg.make_model`` GraphNet at another topology (all weights are per type / relation)."""
    dense = [sg.REL[r] for r in ("global>board", "board>global", "player>global", "global>player", "self")]
    local = ~np.isin(topology.rel, dense)
    if topology.node_type[-1] != sg.NODE_TYPE_IDS["global"]:
        raise AssertionError("the global node must be last")
    dev = base.src.device
    base.src = torch.from_numpy(topology.src[local].astype(np.int64)).to(dev)
    base.dst = torch.from_numpy(topology.dst[local].astype(np.int64)).to(dev)
    base.rel = torch.from_numpy(topology.rel[local].astype(np.int64)).to(dev)
    base.ntype = torch.from_numpy(topology.node_type.astype(np.int64)).to(dev)
    base.counts, base.N = topology.counts, topology.nodes


def make_catmask(torch, base, t: str, seen_cats: dict):
    """Wrap ``base.num[t]``: the numeric copy of a categorical column is set to 0 (= the Base mean) for
    values the Base model never saw, so an unseen value enters through nothing (its embedding row is 0 too)."""
    nn = torch.nn
    cols = [(sg.DENSE_FIELDS[t].index(c), card, seen_cats[c]) for c, card in sg.CATEGORICAL[t].items()]

    class CatMask(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear
            for j, card, seen in cols:
                ok = torch.zeros(card + 1)
                ok[[v for v in seen if 0 <= v < card]] = 1.0
                self.register_buffer(f"ok_{j}", ok)  # index ``card`` = out of range -> masked

        def forward(self, x):
            mean, std = getattr(base, f"mean_{t}"), getattr(base, f"std_{t}")
            x = x.clone()
            for j, card, _ in cols:
                raw = torch.round(x[..., j] * std[j] + mean[j]).long()
                raw = torch.where((raw >= 0) & (raw < card), raw, torch.full_like(raw, card))
                x[..., j] = x[..., j] * getattr(self, f"ok_{j}")[raw]
            return self.linear(x)

    return CatMask  # forward reads ``base``'s stats through the closure (not registered as a submodule)


def transfer(torch, model, topology: sg.Topology, seen: dict, target_stats: dict | None = None) -> dict:
    """Base-trained variant -> a model of ``topology``: zero the parameters of inputs unseen in Base (see the
    module docstring); with ``target_stats`` the unseen numeric columns are standardised with them."""
    base = model.base
    set_topology(torch, base, topology)
    zeroed = {"numeric_columns": {}, "embedding_rows": {}}
    with torch.no_grad():
        for t in sg.NODE_TYPES:
            lin = base.num[t]
            if not isinstance(lin, torch.nn.Linear):
                raise AssertionError("transfer() applied twice")
            unseen = [j for j, ok in enumerate(seen["numeric"][t]) if not ok]
            if unseen:
                lin.weight[:, unseen] = 0.0
                if target_stats is not None:
                    getattr(base, f"mean_{t}")[unseen] = torch.from_numpy(target_stats[t][0][unseen])
                    getattr(base, f"std_{t}")[unseen] = torch.from_numpy(target_stats[t][1][unseen])
            zeroed["numeric_columns"][t] = [sg.DENSE_FIELDS[t][j] for j in unseen]
            for j, card in base.cat_cols[t]:
                c = sg.DENSE_FIELDS[t][j]
                rows = [v for v in range(card) if v not in set(seen["categorical"][t][c])]
                if rows:
                    base.emb[f"{t}_{j}"].weight[rows] = 0.0
                    zeroed["embedding_rows"][f"{t}.{c}"] = rows
            if base.cat_cols[t]:
                base.num[t] = make_catmask(torch, base, t, seen["categorical"][t])(lin)
    return zeroed


def load_base_model(torch, path: Path):
    """A saved R5a variant (``spec`` in the file) or a G1 model (``cg.save_model``), as a variant-like model."""
    blob = torch.load(path, weights_only=False)
    if "spec" not in blob:
        net, _ = cg.load_model(torch, path)
        return wrap_graphnet(torch, net), {"info": {"val_loss": blob.get("val_loss")}}
    top = sg.Topology.from_dict(blob["topology"])
    zero = {t: (np.zeros(len(sg.DENSE_FIELDS[t]), np.float32), np.ones(len(sg.DENSE_FIELDS[t]), np.float32))
            for t in sg.NODE_TYPES}
    model = cgr.make_variant(torch, top, zero, **blob["spec"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


# ====================================================================== shared helpers

def game_losses(z: np.ndarray, y: np.ndarray, row_game: np.ndarray, n_games: int) -> np.ndarray:
    return cb.per_game(cb.row_log_loss(cb.sigmoid(z), y), row_game, n_games)


def fit_intercept(z: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 50) -> float:
    """b minimising the weighted log loss of sigmoid(z + b) (1-D Newton)."""
    b = 0.0
    for _ in range(iters):
        p = cb.sigmoid(z + b)
        g = float(w @ (p - y))
        h = float(w @ (p * (1 - p))) + 1e-12
        b -= g / h
        if abs(g / h) < 1e-10:
            break
    return b


def game_weights_for(row_game: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact game index per row and game weights (every game counts equally)."""
    _, g = np.unique(row_game, return_inverse=True)
    return g, cb.game_weights(g, int(g.max()) + 1)


def boot_mean(per_game: np.ndarray, board: np.ndarray, draws: int, rng) -> np.ndarray:
    ok = ~np.isnan(per_game)
    v, b = per_game[ok], board[ok]
    boards, inv = np.unique(b, return_inverse=True)
    total, count = np.bincount(inv, v), np.bincount(inv).astype(np.float64)
    pick = rng.integers(0, len(boards), size=(draws, len(boards)))
    return total[pick].sum(1) / count[pick].sum(1)


def degradation(shift: np.ndarray, shift_board, ref: np.ndarray, ref_board, draws: int, seed: int) -> dict:
    """mean(shift) - mean(ref) with a 95% CI from independent board bootstraps of the two panels."""
    rng = np.random.default_rng(seed)
    d = boot_mean(shift, shift_board, draws, rng) - boot_mean(ref, ref_board, draws, rng)
    return {"mean": float(np.nanmean(shift) - np.nanmean(ref)), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5))}


def guard_resume(path: Path, config: dict) -> None:
    """Results in a directory are reused only under the configuration that produced them."""
    config = clean(config)
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            raise SystemExit(f"{path.parent}: earlier results were made with another configuration "
                             f"({old} vs {config}); use a new --out")
    else:
        dump(path, config)


def deadline_passed(deadline: float | None) -> bool:
    return deadline is not None and time.time() > deadline


def train_patient(model, batch_fn, n_train: int, predict_val, val_split: cb.Split, *, steps: int, lr: float,
                  batch: int, seed: int, eval_every: int, weights: np.ndarray, log=print, label: str = "",
                  weight_decay: float = 1e-4, seconds: float | None = None, patience: int | None = None) -> dict:
    """``compression_tokens.train_torch`` (AdamW, cosine over ``steps``, best val state) plus early stopping:
    stop after ``patience`` val checks without improvement (default ``S.patience``; None = never).
    ``install_patient_trainer`` puts it in place of ``ct.train_torch`` so part 2's fitter uses it."""
    import copy
    import torch
    patience = S.patience if patience is None else patience
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    w_t = torch.as_tensor(weights, dtype=torch.float32)
    best = {"val_loss": np.inf, "step": 0, "state": copy.deepcopy(model.state_dict())}
    started, step, since, stopped = time.time(), 0, 0, False
    while step < steps:
        model.train()
        idx = rng.integers(0, n_train, size=batch)
        logits, target = batch_fn(idx, rng)
        wb = w_t[idx]
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * wb).sum() \
            / wb.sum()
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % eval_every == 0 or step == steps:
            model.eval()
            v = cb.game_loss(predict_val(), val_split)
            if v < best["val_loss"]:
                best, since = {"val_loss": v, "step": step, "state": copy.deepcopy(model.state_dict())}, 0
            else:
                since += 1
            log(f"{label}: step {step}/{steps} train {loss.item():.4f} val {v:.5f} (best {best['val_loss']:.5f} "
                f"@{best['step']}) {time.time() - started:.0f}s")
            if patience is not None and since >= patience:
                stopped = True
                break
    model.load_state_dict(best["state"])
    model.eval()
    return {"val_loss": best["val_loss"], "best_step": best["step"], "steps": step, "max_steps": steps,
            "early_stopped": stopped, "seconds": round(time.time() - started, 1)}


def install_patient_trainer(patience: int | None) -> None:
    S.patience = patience
    ct.train_torch = train_patient


def wrap_graphnet(torch, net):
    """A G1 ``GraphNet`` with part 2's variant interface (``model(dense, b56)``, ``.base``, ``.uses_b56``)."""
    class G1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = net
            self.uses_b56 = False

        def forward(self, dense, b56_rows=None):
            return self.base(dense)

    return G1()


# ====================================================================== R5a: opponent shift

class S:
    """Per-stage shared state (built in the parent, inherited by forked workers)."""
    out: Path = None
    bwr: Corpus = None
    bwr_b56 = None
    bwr_flat = None
    bbb_flat_test = None
    modes: dict = {}
    seen: dict = {}
    deadline = None
    cfg: dict = {}
    patience = None
    g1_models: Path = None


def part2_config(part2: Path) -> dict:
    path = part2 / "checks.json"
    cfg = {"steps": 450, "batch": 64, "lr": 1e-3, "evals": 4, "val_per_game": 8, "test_per_game": 12,
           "r3_games": 800}
    if path.exists():
        c = json.loads(path.read_text())["config"]
        cfg.update({k: c[k] for k in cfg})
    return cfg


def load_base_graph_state(args, log) -> None:
    """Part 2's ``load_graph_state`` without the eval bank: G1 store, Builder-56, norm stats, val / test
    row subsamples (same rng and order, so the test rows are part 2's)."""
    G = cgr.G
    cfg = part2_config(args.part2)
    t0 = time.time()
    G.store = store = cg.Store(args.data, m1c=args.m1c)
    for s in rb.SPLITS:
        if not np.array_equal(store.split[s].board, rb.State.bbb[f"board_{s}"]):
            raise AssertionError(f"{s}: graph store games differ from part 1's bbb games")
    mean, std = rb.State.bbb["b56_mean"], rb.State.bbb["b56_std"]
    raw = np.load(Path(args.m1c) / "cache" / "b56.npy")
    G.b56 = ((raw - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32)
    del raw
    G.stats = cg.norm_stats(store.table, store.rows["train"], seed=0)
    rng = np.random.default_rng([SEED, 8])
    for s, per in (("val", cfg["val_per_game"]), ("test", cfg["test_per_game"])):
        sp = store.split[s]
        keep = cgr.per_game_subsample(store.rows[s], sp.g, per, rng)
        setattr(G, f"{s}_rows", store.rows[s][keep])
        setattr(G, f"{s}_g", sp.g[keep])
        setattr(G, f"{s}_y", sp.y[keep])
    G.train_cfg = {k: cfg[k] for k in ("steps", "batch", "lr", "evals")}
    log(f"base graph state: {store.table.rows} rows, test subsample {len(G.test_rows)} rows, train cfg "
        f"{G.train_cfg} ({time.time() - t0:.0f}s, rss {rss_mb():.0f} MB)")


def _r5a_task(task: str) -> dict:
    t0 = time.time()
    try:
        fn = _r5a_flat if task == "flat" else (lambda: _r5a_g1(task)) if task in G1_SEEDS else (lambda: _r5a_graph(task))
        return {**fn(), "seconds": round(time.time() - t0, 1), "rss_mb": rss_mb()}
    except Exception as error:  # noqa: BLE001 - reported, the other arms go on
        return {"task": task, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-2000:]}


def _bwr_eval(z: np.ndarray) -> dict:
    bwr = S.bwr
    rows = bwr.sel
    g = bwr.row_game[rows]
    seat = bwr.keys[rows, 1]
    kinds = np.asarray([seat_kind(bwr.games[gi]["seats"][s]) for gi, s in zip(g, seat)])
    rl = cb.row_log_loss(cb.sigmoid(z), bwr.won[rows])
    out = {"bwr_game_loss": cb.per_game(rl, g, bwr.n_games)}
    for kind in ("builder", "weighted", "random"):
        out[f"bwr_game_loss_{kind}"] = cb.per_game(rl, g, bwr.n_games, kinds == kind)
    return out


def _r5a_graph(arm: str) -> dict:
    torch = cg._torch(1)
    G = cgr.G
    seed = cgr.task_seed("r1", "all", 0)       # part 2's R1 all-games unit 0
    mult = np.ones(len(rb.State.bbb["board_train"]))
    train, val = cgr.graph_fitdata("train", mult), cgr.graph_fitdata("val", None)
    fitted, info = rb.ARMS[arm].fit(train, val, {"seed": seed})
    model = fitted.model
    path = S.out / "models" / f"{arm}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "spec": cgr.GRAPH_SPECS[arm][0], "arm": arm,
                "topology": G.store.topology.to_dict(), "graph_version": sg.GRAPH_VERSION, "info": info,
                "seed": seed, "train_cfg": G.train_cfg}, path)
    z_bbb = fitted.logits({"grow": G.test_rows})
    bbb = cb.per_game(cb.row_log_loss(cb.sigmoid(z_bbb), G.test_y), G.test_g, len(rb.State.bbb["board_test"]))
    z = predict_logits(torch, model, S.bwr.table, S.bwr.sel, S.bwr_b56 if model.uses_b56 else None)
    return {"task": arm, "arm": arm, "kind": "graph", "info": info, "val_loss": info["val_loss"], "seed": seed,
            "bbb_game_loss": bbb, **_bwr_eval(z), "model": str(path)}


def _r5a_g1(name: str) -> dict:
    """g_full = G1's converged model (seed 0; ``g_full_s1`` = seed 1), scored on the same rows."""
    torch = cg._torch(1)
    G = cgr.G
    path = S.g1_models / f"graph-s{0 if name == 'g_full' else 1}.pt"
    model, blob = load_base_model(torch, path)
    if sg.Topology.from_dict(torch.load(path, weights_only=False)["topology"]).signature() != \
            G.store.topology.signature():
        raise AssertionError("G1 model topology differs from the bbb store's")
    z_bbb = predict_logits(torch, model, G.store.table, G.test_rows)
    bbb = cb.per_game(cb.row_log_loss(cb.sigmoid(z_bbb), G.test_y), G.test_g, len(rb.State.bbb["board_test"]))
    z_val = predict_logits(torch, model, G.store.table, G.val_rows)
    val = cb.game_loss(cb.sigmoid(z_val), cb.Split(np.zeros((len(G.val_y), 0)), G.val_y, G.val_g,
                                                  np.zeros(len(G.val_y)), np.zeros(int(G.val_g.max()) + 1)))
    z = predict_logits(torch, model, S.bwr.table, S.bwr.sel)
    return {"task": name, "arm": name, "kind": "graph (G1)", "info": blob["info"], "val_loss": val,
            "bbb_game_loss": bbb, **_bwr_eval(z), "model": str(path)}


def _r5a_flat() -> dict:
    G = cgr.G
    mult = np.ones(len(rb.State.bbb["board_train"]))
    train, val = rb.bbb_fitdata("train", mult).compact(), rb.bbb_fitdata("val")
    bbb_X = {"b56": G.b56[G.test_rows].astype(np.float64), "flat": S.bbb_flat_test}
    bwr_X = {"b56": S.bwr_b56.astype(np.float64), "flat": S.bwr_flat}
    n_test = len(rb.State.bbb["board_test"])
    arms = {}
    cache = {"seed": cgr.task_seed("r1", "all", 0)}
    for arm in R5A_FLAT:
        fitted, info = rb.ARMS[arm].fit(train, val, cache)
        bbb = cb.per_game(cb.row_log_loss(cb.sigmoid(fitted.logits(bbb_X)), G.test_y), G.test_g, n_test)
        arms[arm] = {"arm": arm, "kind": "flat", "info": info,
                     "val_loss": rb.weighted_log_loss(fitted.logits(val.X), val.y, val.w),
                     "bbb_game_loss": bbb, **_bwr_eval(fitted.logits(bwr_X))}
    p = float(train.w @ train.y / train.w.sum())
    zc = math.log(p / (1 - p))
    arms["constant"] = {"arm": "constant", "kind": "baseline", "info": {"p": p},
                        "bbb_game_loss": cb.per_game(cb.row_log_loss(np.full(len(G.test_y), p), G.test_y), G.test_g,
                                                     n_test),
                        **_bwr_eval(np.full(len(S.bwr.sel), zc))}
    return {"task": "flat", "arms": arms}


def stage_r5a(args, log) -> None:
    out = args.out / "r5a"
    out.mkdir(parents=True, exist_ok=True)
    S.out, S.g1_models = args.out, args.g1_models
    rb.load_state(args.r, need_flat=True)
    load_base_graph_state(args, log)
    G = cgr.G
    G.train_cfg = {k: R5A_TRAIN[k] for k in ("steps", "batch", "lr", "evals")}
    if args.steps:  # smoke
        G.train_cfg.update(steps=args.steps, evals=max(1, min(G.train_cfg["evals"], args.steps)))
    if args.batch:
        G.train_cfg["batch"] = args.batch
    install_patient_trainer(R5A_TRAIN["patience"])
    S.bwr = bwr = Corpus(args.out / "data" / "bwr")
    if bwr.topology.signature() != G.store.topology.signature():
        raise SystemExit("bwr topology differs from the bbb graph store's")
    mean, std = rb.State.bbb["b56_mean"], rb.State.bbb["b56_std"]
    S.bwr_b56 = ((bwr.b56_sel - mean) / std).astype(np.float32)
    cols = rb.State.bbb["cols"]
    fm, fs = rb.State.bbb["flat_mean"].astype(np.float32), rb.State.bbb["flat_std"].astype(np.float32)
    S.bwr_flat = (bwr.flat_sel[:, cols].astype(np.float32) - fm) / fs
    t0 = time.time()
    S.bbb_flat_test = (rb._read_rows(Path(args.m1c) / "cache" / "flat.npy", G.test_rows, cols) - fm) / fs
    log(f"bwr: {bwr.n_games} games, {len(bwr.sel)} selected rows; bbb test flat rows read in "
        f"{time.time() - t0:.0f}s (rss {rss_mb():.0f} MB)")
    seen_path = args.out / "models" / "base_seen.json"
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seen = base_seen(G.store.table, G.store.rows["train"])
    dump(seen_path, seen)
    log(f"base_seen over {seen['rows']} train rows ({time.time() - t0:.0f}s)")
    graph = list(R5A_GRAPH) if args.graph_arms is None else [a for a in args.graph_arms.split(",") if a]
    tasks = graph + ["flat", *G1_SEEDS]   # long graph fits first
    results = {}
    with mp.get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
        for res in pool.imap_unordered(_r5a_task, tasks):
            if "error" in res:
                log(f"  r5a {res['task']} FAILED: {res['error']}")
                results[res["task"]] = res
                continue
            if res["task"] == "flat":
                for a, v in res["arms"].items():
                    results[a] = {**v, "seconds": res["seconds"]}
            else:
                results[res["task"]] = res
            log(f"  r5a {res['task']} done in {res['seconds']:.0f}s (rss {res['rss_mb']:.0f} MB)")
    dump(out / "results.json", {"results": results, "train_cfg": {**G.train_cfg, "patience": S.patience}, "bwr_games": bwr.n_games,
                                "bwr_rows": int(len(bwr.sel)), "bbb_test_rows": int(len(G.test_rows)),
                                "bwr_meta": {k: bwr.meta[k] for k in ("games_kept", "failed", "rows",
                                                                     "b56_rows_checked")},
                                "seen": seen})
    log(f"r5a: wrote {out / 'results.json'}")


# ====================================================================== R5b: cross-mode transfer

def mode_state(name: str, corpus: Corpus) -> dict:
    """Fixed rows of one mode: test / val / calibration subsamples, train games, norm stats."""
    i = MODES.index(name)
    test = corpus.subsample("test", MODE_TEST_PER_GAME, 70 + i)
    val = corpus.subsample("val", MODE_VAL_PER_GAME, 80 + i)
    cal = corpus.subsample("train", MODE_CAL_PER_GAME, 90 + i)
    train_games = corpus.games_of("train")
    stats = cg.norm_stats(corpus.table, corpus.rows_of(train_games), seed=0)
    return {"corpus": corpus, "test": test, "val": val, "cal": cal, "train_games": train_games, "stats": stats}


def curve_games(ms: dict, n: int, seed: int) -> np.ndarray:
    games = ms["train_games"]
    if n >= len(games):
        return games
    return np.sort(np.random.default_rng([SEED, 51, n, seed]).choice(games, n, replace=False))


def attention_split(corpus: Corpus, rows: np.ndarray, att: np.ndarray) -> dict:
    """Readout attention mass by node category (share, and per node relative to uniform)."""
    top = corpus.topology
    off, cnt, N = top.offsets, top.counts, top.nodes
    att = att.astype(np.float64)
    att = att / att.sum(1, keepdims=True)
    hf = {n: i for i, n in enumerate(sg.DENSE_FIELDS["hex"])}
    vf = {n: i for i, n in enumerate(sg.DENSE_FIELDS["vertex"])}
    ef = {n: i for i, n in enumerate(sg.DENSE_FIELDS["edge"])}
    sea = sg.TERRAIN_IDS["sea"]
    acc: dict[str, list] = {}

    def add(name, a, mask):
        s = acc.setdefault(name, [0.0, 0.0, 0])  # mass, nodes, rows
        s[0] += float((a * mask).sum())
        s[1] += float(mask.sum())
        s[2] += len(a)

    for start in range(0, len(rows), 2048):
        d = corpus.table.assemble(rows[start:start + 2048])
        a = att[start:start + 2048]
        B = len(a)
        ah, av, ae = (a[:, off[t]:off[t] + cnt[t]] for t in ("hex", "vertex", "edge"))
        terr = d["hex"][:, :, hf["terrain"]]
        add("hex land", ah, terr != sea)
        add("hex sea", ah, terr == sea)
        kind, own = d["vertex"][:, :, vf["kind"]], d["vertex"][:, :, vf["owner"]]
        add("vertex empty", av, own == 0)
        add("vertex building", av, (kind >= 1) & (kind <= 3))
        add("vertex knight", av, kind == 4)
        ek = d["edge"][:, :, ef["kind"]]
        add("edge empty", ae, ek == 0)
        add("edge road", ae, ek == 1)
        add("edge ship", ae, ek == 2)
        add("edge all-sea", ae, d["edge"][:, :, ef["land_sides"]] == 0)
        ap = a[:, off["player"]:off["player"] + cnt["player"]]
        r0 = np.zeros_like(ap, bool)
        r0[:, 0] = True
        add("player r0", ap, r0)
        add("player opp", ap, ~r0)
        add("global", a[:, -1:], np.ones((B, 1), bool))
    out = {"nodes": N}
    for name, (mass, nodes, n) in acc.items():
        out[name] = {"share": mass / n, "nodes_per_row": nodes / n,
                     "per_node_vs_uniform": (mass / nodes) * N if nodes else None}
    return out


def r5b_tasks(modes: list[str], seeds: int) -> list[dict]:
    tasks = []
    for m in modes:
        for arm in R5B_ARMS:
            tasks.append({"kind": "zero", "mode": m, "arm": arm})
    for s in range(seeds):
        for n in N_PRIORITY:
            for m in modes:
                for arm in R5B_ARMS:
                    for init in INITS:
                        tasks.append({"kind": "curve", "mode": m, "arm": arm, "n": n, "seed": s, "init": init})
    for t in tasks:
        t["id"] = "|".join(str(t[k]) for k in ("kind", "mode", "arm", "n", "seed", "init") if k in t)
    return tasks


def _base_path(arm: str) -> Path:
    return S.g1_models / "graph-s0.pt" if arm == "g_full" else S.out / "models" / f"{arm}.pt"


def _r5b_task(task: dict) -> dict:
    if deadline_passed(S.deadline):
        return {**task, "skipped": "deadline"}
    t0 = time.time()
    try:
        res = _r5b_zero(task) if task["kind"] == "zero" else _r5b_curve(task)
        return {**task, **res, "seconds": round(time.time() - t0, 1), "rss_mb": rss_mb()}
    except Exception as error:  # noqa: BLE001
        return {**task, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-2000:]}


def _r5b_zero(task: dict) -> dict:
    torch = cg._torch(1)
    ms = S.modes[task["mode"]]
    c = ms["corpus"]
    model, blob = load_base_model(torch, _base_path(task["arm"]))
    zeroed = transfer(torch, model, c.topology, S.seen)
    z, att = predict_logits(torch, model, c.table, ms["test"], want_att=True)
    zc = predict_logits(torch, model, c.table, ms["cal"])
    gc, wc = game_weights_for(c.row_game[ms["cal"]])
    b = fit_intercept(zc, c.won[ms["cal"]], wc)
    y = c.won[ms["test"]]
    g = c.row_game[ms["test"]]
    return {"test_game_loss": game_losses(z, y, g, c.n_games),
            "test_game_loss_recal": game_losses(z + b, y, g, c.n_games), "intercept": b,
            "mean_pred": float(cb.sigmoid(z).mean()), "attention": attention_split(c, ms["test"], att),
            "zeroed": zeroed, "base_val_loss": blob["info"].get("val_loss")}


def _r5b_curve(task: dict) -> dict:
    torch = cg._torch(1)
    seed = int(np.random.SeedSequence([SEED, 72, MODES.index(task["mode"]), R5B_ARMS.index(task["arm"]),
                                       task["n"], task["seed"]]).generate_state(1)[0] % 2**31)
    torch.manual_seed(seed)
    ms = S.modes[task["mode"]]
    c = ms["corpus"]
    if task["init"] == "scratch":
        model = cgr.make_variant(torch, c.topology, ms["stats"], **cgr.GRAPH_SPECS[task["arm"]][0])
        lr = S.cfg["lr"]
    else:
        model, _ = load_base_model(torch, _base_path(task["arm"]))
        transfer(torch, model, c.topology, S.seen, ms["stats"])
        lr = S.cfg["ft_lr"]
    games = curve_games(ms, task["n"], task["seed"])
    rows = c.rows_of(games)
    y = c.won[rows]
    _, w = game_weights_for(c.row_game[rows])
    yt = torch.from_numpy(y.astype(np.float32))

    def batch_fn(idx, rng):
        return model(c.table.assemble(rows[idx]), None)[0], yt[torch.from_numpy(idx)]

    vg, _ = game_weights_for(c.row_game[ms["val"]])
    vsplit = cb.Split(np.zeros((len(vg), 0)), c.won[ms["val"]], vg, np.zeros(len(vg), np.int64),
                      np.zeros(int(vg.max()) + 1))
    info = ct.train_torch(model, batch_fn, len(rows),
                          lambda: cb.sigmoid(predict_logits(torch, model, c.table, ms["val"])), vsplit,
                          steps=S.cfg["steps"], lr=lr, batch=S.cfg["batch"], seed=seed,
                          eval_every=max(1, S.cfg["steps"] // S.cfg["evals"]), weights=w, log=lambda m: None)
    want_att = task["n"] == max(R5B_NS) and task["seed"] == 0
    pred = predict_logits(torch, model, c.table, ms["test"], want_att=want_att)
    z, att = pred if want_att else (pred, None)
    out = {"test_game_loss": game_losses(z, c.won[ms["test"]], c.row_game[ms["test"]], c.n_games),
           "info": info, "val_loss": info["val_loss"], "train_games": int(len(games)), "train_rows": int(len(rows)),
           "lr": lr, "torch_seed": seed}
    if want_att:
        out["attention"] = attention_split(c, ms["test"], att)
    return out


def mode_baselines(name: str, ms: dict) -> dict:
    """Constant and own-VP logistic (own true VP, own minus best opponent public VP), fit on all train games."""
    c = ms["corpus"]
    pf = {f: i for i, f in enumerate(sg.PLAYER_FIELDS)}

    def vp_features(rows):
        p = c.table.a["player"][rows].astype(np.float64)
        own = p[:, 0, pf["hand.true_vp"]]
        opp = p[:, 1:, pf["public_vp"]].max(1)
        return np.stack([own, own - opp], 1)

    train = c.rows_of(ms["train_games"])
    _, w = game_weights_for(c.row_game[train])
    y = c.won[train]
    p = float(w @ y / w.sum())
    X = vp_features(train)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    beta = cb.fit_logistic(cb.design((X - mu) / sd, [0, 1]), y, w)
    test = ms["test"]
    yt, gt = c.won[test], c.row_game[test]
    zt = cb.design((vp_features(test) - mu) / sd, [0, 1]) @ beta
    return {"constant": {"p": p, "test_game_loss": cb.per_game(cb.row_log_loss(np.full(len(yt), p), yt), gt,
                                                                c.n_games)},
            "own_vp": {"beta": beta.tolist(), "test_game_loss": game_losses(zt, yt, gt, c.n_games)}}


def stage_r5b(args, log) -> None:
    out = args.out / "r5b"
    out.mkdir(parents=True, exist_ok=True)
    S.out, S.deadline, S.g1_models = args.out, args.deadline, args.g1_models
    install_patient_trainer(R5B_TRAIN["patience"])
    S.seen = json.loads((args.out / "models" / "base_seen.json").read_text())
    missing = [a for a in R5B_ARMS if not _base_path(a).exists()]
    if missing:
        raise SystemExit(f"Base models missing (R5a failed?): {missing}")
    S.cfg = {"steps": args.steps or R5B_TRAIN["steps"], "batch": args.batch or R5B_TRAIN["batch"],
             "lr": R5B_TRAIN["lr"], "ft_lr": args.ft_lr, "evals": R5B_TRAIN["evals"], "patience": S.patience}
    modes = [m for m in args.modes.split(",") if m and (args.out / "data" / m / "store.npz").exists()]
    base = {}
    for m in modes:
        t0 = time.time()
        S.modes[m] = ms = mode_state(m, Corpus(args.out / "data" / m))
        base[m] = mode_baselines(m, ms)
        c = ms["corpus"]
        log(f"r5b {m}: {c.n_games} games, {c.table.rows} rows, {c.topology.nodes} nodes; test {len(ms['test'])} / "
            f"val {len(ms['val'])} / cal {len(ms['cal'])} rows; constant "
            f"{np.nanmean(base[m]['constant']['test_game_loss']):.4f}, own-VP "
            f"{np.nanmean(base[m]['own_vp']['test_game_loss']):.4f} ({time.time() - t0:.0f}s, rss {rss_mb():.0f} MB)")
    dump(out / "baselines.json", {"baselines": base, "cfg": S.cfg, "modes": modes,
                                  "games": {m: {s: int(len(S.modes[m]["corpus"].games_of(s))) for s in SPLITS}
                                            for m in modes},
                                  "boards": {m: S.modes[m]["corpus"].board.tolist() for m in modes}})
    kinds = set(args.kinds.split(","))
    tasks = [t for t in r5b_tasks(modes, args.seeds) if t["kind"] in kinds]
    path = out / "results.jsonl"
    ident = {m: {"games": S.modes[m]["corpus"].n_games, "rows": int(S.modes[m]["corpus"].table.rows)} for m in modes}
    models = {a: str(_base_path(a)) for a in R5B_ARMS}
    guard_resume(out / "run-config.json", {"cfg": S.cfg, "seeds": args.seeds, "corpora": ident, "models": models})
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text().splitlines()
                if x.strip() and "skipped" not in json.loads(x) and "error" not in json.loads(x)}
    tasks = [t for t in tasks if t["id"] not in done]
    log(f"r5b: {len(tasks)} tasks ({len(done)} done) on {args.workers} workers, cfg {S.cfg}, deadline "
        f"{time.strftime('%H:%M', time.localtime(args.deadline)) if args.deadline else 'none'}")
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, path.open("a") as f:
        for k, res in enumerate(pool.imap(_r5b_task, tasks, chunksize=1), 1):
            if "skipped" in res:
                continue
            f.write(json.dumps(clean(res), allow_nan=False) + "\n")
            f.flush()
            status = f"FAILED {res['error']}" if "error" in res else (
                f"test {np.nanmean(np.asarray(res['test_game_loss'], np.float64)):.4f}")
            log(f"  {k}/{len(tasks)} {res['id']} {status} {res.get('seconds', 0):.0f}s "
                f"(rss {res.get('rss_mb', 0):.0f} MB, {time.time() - t0:.0f}s elapsed)")
    log(f"r5b: finished in {time.time() - t0:.0f}s")


# ====================================================================== R3 extra (part 2's R3, more retrains)

def _r3_task(task: dict) -> dict:
    if deadline_passed(S.deadline):
        return {"id": cgr.task_id(task), "skipped": "deadline"}
    try:
        return cgr.run_task(task)
    except Exception as error:  # noqa: BLE001
        return {"id": cgr.task_id(task), "error": f"{type(error).__name__}: {error}"}


def r3_namespace(args, boots: int) -> Namespace:
    """Part 2's run arguments (same data, bank, R3 subset of 800 games, val / test subsamples), converged budget."""
    c = part2_config(args.part2)
    return Namespace(r=args.r, data=args.data, m1c=args.m1c, eval_bank=args.eval_bank,
                     arms=",".join(R3_ARMS), r1_ns="", resamples=3, boots=boots, r3_games=c["r3_games"],
                     steps=args.steps or R3_TRAIN["steps"], batch=args.batch or R3_TRAIN["batch"], lr=R3_TRAIN["lr"],
                     evals=R3_TRAIN["evals"], val_per_game=c["val_per_game"], test_per_game=c["test_per_game"])


def stage_r3conv(args, log) -> None:
    """Part 2's R3 (board-bootstrap retrains of one 800-game subset; pick stability / tails on the eval bank)
    with every graph fit trained to val early stopping, and g_depth1 / g_full included."""
    out = args.out / "r3-converged"
    out.mkdir(parents=True, exist_ok=True)
    S.deadline = args.deadline
    install_patient_trainer(R3_TRAIN["patience"])
    first = 0
    ns = r3_namespace(args, args.boots)
    for c in cgr.load_graph_state(ns, log):
        log(c)
    tasks = [t for t in cgr.make_tasks(ns) if t["test"] == "r3"]
    path = out / "results.jsonl"
    guard_resume(out / "run-config.json", {"train_cfg": {**cgr.G.train_cfg, "patience": S.patience},
                                           **{k: str(getattr(ns, k)) for k in ("r", "data", "m1c", "eval_bank",
                                                                              "r3_games", "val_per_game",
                                                                              "test_per_game", "arms")}})
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text().splitlines() if x.strip()}
    tasks = [t for t in tasks if cgr.task_id(t) not in done]
    tasks.sort(key=lambda t: (t["unit"], rb.ARMS[t["arms"][0]].source != "graph"))
    dump(out / "config.json", {"namespace": {k: str(v) for k, v in vars(ns).items()}, "boots": args.boots,
                               "train_cfg": {**cgr.G.train_cfg, "patience": S.patience}, "first_unit": first})
    log(f"r3conv: {len(tasks)} tasks (units 0..{args.boots - 1}) on {args.workers} workers, train {cgr.G.train_cfg}")
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, path.open("a") as f:
        for k, res in enumerate(pool.imap(_r3_task, tasks, chunksize=1), 1):
            if "skipped" in res:
                continue
            if "error" in res:
                log(f"  {k}/{len(tasks)} {res['id']} FAILED {res['error']}")
                continue
            f.write(json.dumps(res, allow_nan=False, default=rb._jsonable) + "\n")
            f.flush()
            log(f"  {k}/{len(tasks)} {res['id']} {res['seconds']:.0f}s (rss {res['rss_mb']:.0f} MB, "
                f"{time.time() - t0:.0f}s elapsed)")
    log(f"r3conv: finished in {time.time() - t0:.0f}s")


# ====================================================================== report

def _mean(x) -> float | None:
    a = np.asarray([np.nan if v is None else v for v in x], np.float64)
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def _arr(x) -> np.ndarray:
    return np.asarray([np.nan if v is None else v for v in x], np.float64)


def analyse_r5a(path: Path, draws: int) -> dict:
    blob = json.loads(path.read_text())
    res = {a: v for a, v in blob["results"].items() if "error" not in v}
    bbb_board = rb.State.bbb["board_test"]
    bwr_meta_games = json.loads((path.parents[1] / "data" / "bwr" / "meta.json").read_text())["games"]
    bwr_board = np.asarray([g["board_index"] for g in bwr_meta_games])
    arms = {}
    for a, v in res.items():
        bbb, bwr = _arr(v["bbb_game_loss"]), _arr(v["bwr_game_loss"])
        arms[a] = {"kind": v.get("kind"), "val": v.get("val_loss"), "bbb": _mean(v["bbb_game_loss"]),
                   "bwr": _mean(v["bwr_game_loss"]),
                   "degradation": degradation(bwr, bwr_board, bbb, bbb_board, draws, 1),
                   "bwr_by_seat": {k: _mean(v[f"bwr_game_loss_{k}"]) for k in ("builder", "weighted", "random")},
                   "seconds": v.get("seconds")}
    pairs = {}
    for a, b in R5A_PAIRS:
        if a in res and b in res:
            da = _arr(res[a]["bwr_game_loss"]) - _arr(res[b]["bwr_game_loss"])
            db = _arr(res[a]["bbb_game_loss"]) - _arr(res[b]["bbb_game_loss"])
            pairs[f"{a} - {b}"] = {"bwr": cb.board_bootstrap(da, bwr_board, draws=draws, seed=2),
                                   "bbb": cb.board_bootstrap(db, bbb_board, draws=draws, seed=3),
                                   "degradation_diff": degradation(da, bwr_board, db, bbb_board, draws, 4)}
    # does more compression degrade less? graph ladder g_full > g_bneck2 / g_depth1, flat raw > 56 > PLS-d2
    errors = {a: v["error"] for a, v in blob["results"].items() if "error" in v}
    return {"arms": arms, "pairs": pairs, "errors": errors, "bwr_games": blob["bwr_games"],
            "bwr_rows": blob["bwr_rows"], "bbb_test_rows": blob["bbb_test_rows"], "bwr_meta": blob["bwr_meta"],
            "train_cfg": blob["train_cfg"], "zeroed_inputs_on_transfer": {
                "numeric_unseen": {t: [sg.DENSE_FIELDS[t][j] for j, ok in enumerate(v) if not ok]
                                   for t, v in blob["seen"]["numeric"].items()}}}


def analyse_r5b(directory: Path, draws: int) -> dict:
    meta = json.loads((directory / "baselines.json").read_text())
    lines = [json.loads(x) for x in (directory / "results.jsonl").read_text().splitlines() if x.strip()] \
        if (directory / "results.jsonl").exists() else []
    latest = {}
    for x in lines:
        latest[x["id"]] = x
    lines = [x for x in latest.values() if "error" not in x]
    errors = [{"id": x["id"], "error": x["error"]} for x in latest.values() if "error" in x]
    out = {"cfg": meta["cfg"], "games": meta["games"], "modes": {}, "errors": errors, "fits_done": len(lines)}
    for m in meta["modes"]:
        board = np.asarray(meta["boards"][m])
        base = meta["baselines"][m]
        const = _arr(base["constant"]["test_game_loss"])
        mo = {"constant": _mean(base["constant"]["test_game_loss"]), "base_rate": base["constant"]["p"],
              "own_vp": _mean(base["own_vp"]["test_game_loss"]), "zero_shot": {}, "curve": {}, "paired": {},
              "attention": {}, "transfer_fraction": {}}
        zs = {x["arm"]: x for x in lines if x["mode"] == m and x["kind"] == "zero"}
        for arm, x in zs.items():
            mo["zero_shot"][arm] = {"raw": _mean(x["test_game_loss"]), "recal": _mean(x["test_game_loss_recal"]),
                                    "intercept": x["intercept"], "mean_pred": x["mean_pred"],
                                    "recal_vs_constant": cb.board_bootstrap(_arr(x["test_game_loss_recal"]) - const,
                                                                            board, draws=draws, seed=5)}
            mo["attention"][f"zero-shot {arm}"] = x["attention"]
        curve = [x for x in lines if x["mode"] == m and x["kind"] == "curve"]
        for arm in R5B_ARMS:
            for n in R5B_NS:
                cell = {}
                per_init = {}
                for init in INITS:
                    xs = [x for x in curve if x["arm"] == arm and x["n"] == n and x["init"] == init]
                    if xs:
                        L = np.stack([_arr(x["test_game_loss"]) for x in xs])
                        per_init[init] = (L, sorted(x["seed"] for x in xs))
                        cell[init] = {"mean": float(np.nanmean(np.nanmean(L, 0))), "seeds": len(xs),
                                      "by_seed": [float(np.nanmean(r)) for r in L]}
                    for x in xs:
                        if "attention" in x:
                            mo["attention"][f"{init} {arm} n={n}"] = x["attention"]
                if cell:
                    mo["curve"].setdefault(arm, {})[str(n)] = cell
                if len(per_init) == 2:
                    common = sorted(set(per_init["scratch"][1]) & set(per_init["finetune"][1]))
                    if common:
                        def pick(init):
                            L, seeds = per_init[init]
                            return np.nanmean(L[[seeds.index(s) for s in common]], 0)
                        mo["paired"][f"{arm} n={n} finetune - scratch"] = cb.board_bootstrap(
                            pick("finetune") - pick("scratch"), board, draws=draws, seed=6)
                        if arm in zs:
                            mo["paired"][f"{arm} n={n} finetune - zero-shot recal"] = cb.board_bootstrap(
                                pick("finetune") - _arr(zs[arm]["test_game_loss_recal"]), board, draws=draws, seed=7)
            full = mo["curve"].get(arm, {}).get(str(max(R5B_NS)), {}).get("scratch")
            if arm in zs and full and mo["constant"] is not None:
                gain = mo["constant"] - full["mean"]
                mo["transfer_fraction"][arm] = {
                    "zero_shot_recal_gain": mo["constant"] - mo["zero_shot"][arm]["recal"],
                    "scratch_all_gain": gain,
                    "fraction": (mo["constant"] - mo["zero_shot"][arm]["recal"]) / gain if gain > 0 else None}
        out["modes"][m] = mo
    return out


def analyse_r3conv(args, log) -> dict:
    """Part 1 / part 2 metrics (``rb.analyse``: mean, sd, p5, agreement, regret, CVaR10) and verdicts on the
    complete converged R3 units (every arm present)."""
    rb.load_state(args.r, need_flat=False)
    lines = [json.loads(x) for x in (args.out / "r3-converged" / "results.jsonl").read_text().splitlines()
             if x.strip()]
    units = cgr.merge_units(lines).get("r3", [])
    complete = [u for u in units if all(a in u["arms"] for a in R3_ARMS)]
    out = {"units_total": len(units), "units_complete": len(complete),
           "fit_info": {a: [{k: x["arms"][a]["info"].get(k) for k in ("val_loss", "best_step", "steps",
                                                                       "early_stopped", "seconds")}
                            for x in lines if a in x["arms"]] for a in R3_ARMS if rb.ARMS[a].source == "graph"}}
    if len(complete) >= 2:
        a = rb.analyse({"r3": complete}, args.rounds, log, pairs=list(R3_PAIRS))
        out["analysis"] = rb._strip(a)["r3"]
        V = rb.verdicts(a, pairs=list(R3_PAIRS))
        out["verdicts"] = V
        out["combined_verdicts"] = cgr.combined_verdicts(V, list(R3_PAIRS))
    return out


def fmt(x, d=4, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def fci(c, d=4):
    return f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}]"


def write_report(out: Path, r: dict) -> None:
    L = ["# R5: robustness of compression under shift (graph + flat models)", "",
         f"Generated {r['generated']}. Status: {r['status']}. Development data (Builder self-play corpora); "
         "exploratory. Lower log loss is better; CIs are 95% board bootstraps.", ""]
    a = r.get("r5a")
    L += ["## R5a: opponent shift (train bbb Builder self-play -> test bwr: Builder + weighted + random seats)", ""]
    if isinstance(a, dict) and "arms" in a:
        L += [f"bbb test: part 2's per-game subsample ({a['bbb_test_rows']} rows); bwr: {a['bwr_games']} games, "
              f"{a['bwr_rows']} rows (24 per game). Trained graph arms: {a['train_cfg']}; g_full = G1 seed 0.", "",
              "| arm | val (bbb) | bbb test | bwr | degradation bwr − bbb [CI] | bwr Builder seats | weighted | random |",
              "|---|---|---|---|---|---|---|---|"]
        for arm, v in a["arms"].items():
            s = v["bwr_by_seat"]
            L.append(f"| {arm} | {fmt(v['val'])} | {fmt(v['bbb'])} | {fmt(v['bwr'])} | {fci(v['degradation'])} | "
                     f"{fmt(s['builder'])} | {fmt(s['weighted'])} | {fmt(s['random'])} |")
        L += ["", "Paired (first − second; negative = first better):", "",
              "| pair | bbb test | bwr | degradation difference |", "|---|---|---|---|"]
        for p, v in a["pairs"].items():
            L.append(f"| {p} | {fci(v['bbb'])} | {fci(v['bwr'])} | {fci(v['degradation_diff'])} |")
        if a["errors"]:
            L += ["", f"Failed arms: {a['errors']}"]
    else:
        L.append(f"Not available: {a}")
    b = r.get("r5b")
    L += ["", "## R5b: cross-mode transfer of the Base-trained graph models", ""]
    if isinstance(b, dict) and "modes" in b:
        L += [f"Fits done: {b['fits_done']}; budget per fit {b['cfg']} (scratch lr = lr, fine-tune lr = ft_lr). "
              f"Games per split: {b['games']}.", ""]
        for m, mo in b["modes"].items():
            L += [f"### {m}", "", f"Constant (base rate {mo['base_rate']:.3f}) {fmt(mo['constant'])}; "
                  f"own-VP logistic {fmt(mo['own_vp'])}.", "",
                  "| arm | zero-shot | zero-shot + intercept | intercept | recal − constant [CI] | "
                  "fraction of scratch-all gain |", "|---|---|---|---|---|---|"]
            for arm, z in mo["zero_shot"].items():
                tf = mo["transfer_fraction"].get(arm, {})
                L.append(f"| {arm} | {fmt(z['raw'])} | {fmt(z['recal'])} | {z['intercept']:+.3f} | "
                         f"{fci(z['recal_vs_constant'])} | {fmt(tf.get('fraction'), 2)} |")
            L += ["", "Learning curve (test log loss, mean over seeds; scratch / fine-tune):", "",
                  "| arm | " + " | ".join(f"n={n}" for n in R5B_NS) + " |", "|---" * (len(R5B_NS) + 1) + "|"]
            for arm, cells in mo["curve"].items():
                row = []
                for n in R5B_NS:
                    c = cells.get(str(n), {})
                    row.append(f"{fmt(c.get('scratch', {}).get('mean'))} / {fmt(c.get('finetune', {}).get('mean'))}"
                               f" ({c.get('scratch', {}).get('seeds', 0)}/{c.get('finetune', {}).get('seeds', 0)} seeds)")
                L.append(f"| {arm} | " + " | ".join(row) + " |")
            if mo["paired"]:
                L += ["", "| paired (negative = first better) | mean [CI] |", "|---|---|"]
                for p, v in mo["paired"].items():
                    L.append(f"| {p} | {fci(v)} |")
            if mo["attention"]:
                cats = ["hex land", "hex sea", "vertex empty", "vertex building", "vertex knight", "edge empty",
                        "edge road", "edge ship", "edge all-sea", "player r0", "player opp", "global"]
                L += ["", "Readout attention on test rows: share of mass / per node vs uniform:", "",
                      "| model | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
                for name, att in mo["attention"].items():
                    cells = []
                    for c in cats:
                        v = att.get(c)
                        cells.append("—" if not v or v["nodes_per_row"] == 0 else
                                     f"{v['share']:.3f} / {fmt(v['per_node_vs_uniform'], 2)}")
                    L.append(f"| {name} | " + " | ".join(cells) + " |")
            L.append("")
        if b["errors"]:
            L += [f"Failed fits: {len(b['errors'])}, e.g. {b['errors'][:3]}", ""]
    else:
        L.append(f"Not available: {b}")
    c = r.get("r3_converged")
    L += ["", "## Converged R3: pick stability of board-bootstrap retrains (800 games, val early stopping)", ""]
    if isinstance(c, dict) and "units_total" in c:
        L.append(f"Complete bootstrap units (all {len(R3_ARMS)} arms): {c['units_complete']} of {c['units_total']}.")
        for arm, fits in c["fit_info"].items():
            if fits:
                L.append(f"- {arm}: best step {[f['best_step'] for f in fits]}, steps run {[f['steps'] for f in fits]}, "
                         f"val {[round(f['val_loss'], 4) for f in fits if f['val_loss'] is not None]}")
        for label in ("analysis",):
            g = c.get(label)
            if not g:
                continue
            for key, grp in g.items():
                if key.startswith("_") or "arms" not in grp:
                    continue
                L += ["", f"**{key}**", "", "| arm | units | mean Δwin | agreement | p5 | CVaR10 regret |",
                      "|---|---|---|---|---|---|"]
                for arm, v in grp["arms"].items():
                    L.append(f"| {arm} | {v['units']} | {v['mean']:+.4f} | {v['agreement']:.3f} "
                             f"[{v['ci']['agreement'][0]:.3f}, {v['ci']['agreement'][1]:.3f}] | {v['p5']:+.4f} | "
                             f"{v['cvar10']:.3f} |")
                L += ["", "| pair | Δ agreement [CI] | Δ mean [CI] |", "|---|---|---|"]
                for p, v in grp["paired"].items():
                    ag, mn = v["agreement"], v["mean"]
                    L.append(f"| {p} | {ag['diff']:+.3f} [{ag['ci'][0]:+.3f}, {ag['ci'][1]:+.3f}] | "
                             f"{mn['diff']:+.4f} [{mn['ci'][0]:+.4f}, {mn['ci'][1]:+.4f}] |")
        if c.get("combined_verdicts"):
            L += ["", "Verdicts (\"first arm more stable\", part 1's rule over R3 sd/agreement/p5 and R4 tails):", "",
                  "| pair | better | worse | equal | mean better/worse | verdict |", "|---|---|---|---|---|---|"]
            for p, v in c["combined_verdicts"].items():
                L.append(f"| {p} | {v['better']} | {v['worse']} | {v['equal']} | {v['mean_better']}/{v['mean_worse']} "
                         f"| {v['verdict']} |")
    else:
        L.append(f"Not available: {c}")
    L += ["", "## Checks and resources", ""] + [f"- {x}" for x in r.get("checks", [])]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


def stage_report(args, log) -> None:
    r = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "status": args.status, "checks": []}
    for corpus in ("bwr", *MODES):
        p = args.out / "data" / corpus / "meta.json"
        if p.exists():
            m = json.loads(p.read_text())
            r["checks"].append(f"{corpus}: {m['games_kept']}/{m['games_requested']} games, {m['rows']} rows, "
                               f"{m['store_mb']:.0f} MB store, {m['games_with_static_change']} games with a static "
                               f"change (new block), {len(m['failed'])} dropped"
                               + (f"; Builder-56 aligned on {m['b56_rows_checked']} rows, flat layout = bbb's"
                                  if corpus == "bwr" else ""))
    try:
        rb.load_state(args.r, need_flat=False)
    except Exception as error:  # noqa: BLE001
        r["checks"].append(f"part 1 state not loadable: {error}")
    for key, fn in (("r5a", lambda: analyse_r5a(args.out / "r5a" / "results.json", args.draws)),
                    ("r5b", lambda: analyse_r5b(args.out / "r5b", args.draws)),
                    ("r3_converged", lambda: analyse_r3conv(args, log))):
        try:
            r[key] = fn()
        except FileNotFoundError as error:
            r[key] = f"not run yet ({error.filename})"
        except Exception as error:  # noqa: BLE001 - a broken section must not lose the others
            r[key] = f"analysis failed: {type(error).__name__}: {error}"
            log(f"report {key}: {traceback.format_exc()[-1500:]}")
    dump(args.out / "report.json", r)
    write_report(args.out, r)
    log(f"report ({args.status}): wrote {args.out / 'REPORT.md'}")


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("extract", "r5a", "r5b", "r3conv", "report"))
    parser.add_argument("--out", type=Path, default=WORK / "r5")
    parser.add_argument("--part2", type=Path, default=WORK / "r-graph")
    parser.add_argument("--r", type=Path, default=WORK / "r")
    parser.add_argument("--data", type=Path, default=WORK / "g1" / "data")
    parser.add_argument("--m1c", type=Path, default=WORK / "m1c")
    parser.add_argument("--g1-models", type=Path, default=WORK / "g1" / "models")
    parser.add_argument("--eval-bank", type=Path, default=WORK / "bank" / "base-p100-n64")
    parser.add_argument("--kinds", default="zero,curve", help="r5b: zero, curve")
    parser.add_argument("--boots", type=int, default=8, help="r3conv: bootstrap retrains")
    parser.add_argument("--corpus", choices=tuple(CORPORA), default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke: games per corpus")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--graph-arms", default=None, help="r5a: graph arms to train (default R5A_GRAPH)")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=None, help="r5b / r3conv max steps per fit (smoke)")
    parser.add_argument("--batch", type=int, default=None, help="r5b / r3conv batch (smoke)")
    parser.add_argument("--ft-lr", type=float, default=3e-4)
    parser.add_argument("--deadline", type=float, default=None, help="epoch seconds: launch no new fit after it")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--status", default="partial")
    args = parser.parse_args(argv)
    if args.workers > 4:
        parser.error("at most 4 worker processes on this shared machine")
    args.out.mkdir(parents=True, exist_ok=True)
    log = cg.Logger(args.out / "r5.log")
    log(f"start {args.stage}: {' '.join(sys.argv[1:] if argv is None else argv)}")
    if args.stage == "extract":
        if args.corpus is None:
            parser.error("extract needs --corpus")
        stage_extract(args, log)
    elif args.stage == "r5a":
        stage_r5a(args, log)
    elif args.stage == "r5b":
        stage_r5b(args, log)
    elif args.stage == "r3conv":
        stage_r3conv(args, log)
    else:
        stage_report(args, log)
    log(f"end {args.stage}: rss {rss_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
