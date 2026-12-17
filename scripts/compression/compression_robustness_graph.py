#!/usr/bin/env python3
"""State-compression milestone R (part 2, graph arms): does STRUCTURAL compression inside the graph
model buy robustness the way input compression (PLS) does?

Arms are variants of the G1 graph attention network (``compression_graph``), registered through part
1's ``register_arm`` hook (source ``graph``) so they get part 1's metrics, CIs and verdict rules
(``compression_robustness.analyse`` / ``verdicts``):

- ``g_full``: G1 as is (3 layers, attention-pool readout -> G1's MLP head).
- ``g_bneck2`` / ``g_bneck8``: readout -> linear d-dim code -> G1's head on the code (bandwidth). The head
  after the code stays nonlinear on purpose: a linear code followed by a linear logistic head is the
  same function class for every d >= 1 (it collapses to one linear direction), so d would not matter.
- ``g_depth1``: 1 message-passing layer (locality).
- ``g_b56``: Builder-56 (part 1's standardisation) added to the global node's input embedding through a
  linear map (prior knowledge); ``g_b56_bneck2`` = the same with the 2-dim code.

Flat reference arms (part 1's fitters, unchanged): ``pls_d2`` and ``logit_56``, rerun here on exactly
the same training games / bootstrap multiplicities as the graph arms (matched size and retrains).

Training (turn-start win labels, bbb train split = part 1's): graph rows from the G1 store (all rows of
the chosen games, game weights x multiplicity), fixed budget per fit for every graph arm (``--steps``
x ``--batch``, AdamW + cosine via ``compression_tokens.train_torch``, best state on a per-game
subsample of val rows). Normalisation stats are computed once on train rows and shared. Flat arms use
part 1's cached (25%-thinned) turn-start rows of the same games.

Scoring: the eval bank's afterstates are re-derived with G3's code (``compression_pairwise_graph
.Prepared``: as_is and projected graphs) and mapped row by row onto part 1's eval-bank rows
(candidate, weight and Builder-56 checked equal), so every arm is scored by part 1's
``score_bank``/``picks_from_scores`` (weighted mean win probability, first argmax).

Tests: R1 at n in {100, 400, all} games x 3 resamples (part 1's sample seeds, so the flat arms
reproduce part 1's fits); R3 = ``--boots`` board-bootstrap retrains of one fixed ``--r3-games`` game
subset (graph retrains also get a fresh init/batch seed); R4 = tails of the R3 retrains. R2 is not run
(see the report). Test log loss is on a per-game subsample of test rows, the same rows for every arm.

    python scripts/compression_robustness_graph.py run --out ../r-graph [--workers 4]
    python scripts/compression_robustness_graph.py report --out ../r-graph

``run`` appends finished (unit, arm) results to OUT/results.jsonl and skips ones already there (resume).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_graph as cg  # noqa: E402
import compression_robustness as rb  # noqa: E402
import compression_tokens as ct  # noqa: E402

SEED = rb.SEED
WORK = ROOT.parent
GRAPH_SPECS = {
    "g_full": ({}, "G1 graph net as is (3 layers, attention-pool readout, MLP head)"),
    "g_bneck2": ({"bottleneck": 2}, "G1 readout -> linear 2-dim code -> MLP head (bandwidth)"),
    "g_bneck8": ({"bottleneck": 8}, "G1 readout -> linear 8-dim code -> MLP head (bandwidth)"),
    "g_depth1": ({"layers": 1}, "G1 with 1 message-passing layer (locality)"),
    "g_b56": ({"b56": True}, "G1 + standardised Builder-56 into the global node (prior knowledge)"),
    "g_b56_bneck2": ({"b56": True, "bottleneck": 2}, "g_b56 with the 2-dim code"),
}
FLAT_ARMS = ("pls_d2", "logit_56")
# first = the more compressed (or, for g_b56, the one with the prior); the prediction is "first is more stable"
PRIMARY = (("g_bneck2", "g_full"), ("g_depth1", "g_full"), ("g_b56", "g_full"), ("pls_d2", "g_full"),
           ("pls_d2", "g_b56_bneck2"))
EXTRA = (("g_bneck8", "g_full"), ("g_bneck2", "g_bneck8"), ("g_b56_bneck2", "g_b56"), ("pls_d2", "logit_56"))
PAIRS = PRIMARY + EXTRA
R1_KEYS = ("100", "400")


# ====================================================================== model

def make_variant(torch, topology, stats: dict, *, layers: int = 3, bottleneck: int | None = None,
                 b56: bool = False, b56_dim: int = 56):
    """A G1 ``GraphNet`` (``cg.make_model`` with ``cg.CONFIG``) wrapped with an optional readout code and an
    optional Builder-56 input on the global node. With neither, ``forward`` equals the base model's."""
    nn = torch.nn
    config = {**cg.CONFIG, "layers": layers}
    base = cg.make_model(torch, topology, stats, **config)
    dim, queries = config["dim"], config["queries"]

    class Variant(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.bottleneck, self.uses_b56 = bottleneck, b56
            if bottleneck is not None:
                self.code = nn.Linear(queries * dim, bottleneck)
                base.head[0] = nn.Linear(bottleneck, base.head[0].out_features)
            if b56:
                self.inject = nn.Linear(b56_dim, dim)

        def encode(self, dense: dict, b56_rows=None):
            """Pooled readout [B, queries*dim] (or the code [B, d]) and readout attention."""
            m = self.base
            parts = []
            for t in cg.sg.NODE_TYPES:
                raw = torch.as_tensor(dense[t])
                x = (raw.float() - getattr(m, f"mean_{t}")) / getattr(m, f"std_{t}")
                h = m.num[t](x)
                for j, card in m.cat_cols[t]:
                    h = h + m.emb[f"{t}_{j}"](raw[..., j].long().clamp(0, card - 1))
                parts.append(h)
            h = torch.cat(parts, 1)
            B = h.shape[0]
            h = h + m.type_emb(m.ntype)[None]
            if self.uses_b56:
                if b56_rows is None:
                    raise ValueError("this variant needs Builder-56 rows")
                g = h[:, -1:] + self.inject(torch.as_tensor(b56_rows, dtype=torch.float32))[:, None]
                h = torch.cat([h[:, :-1], g], 1)
            for layer in m.layers:
                h = layer(h, m.src, m.dst, m.rel)
            h = m.norm(h)
            scores = torch.einsum("qd,bnd->bqn", m.query, m.key(h)) / dim ** 0.5
            att = scores.softmax(-1)
            pooled = torch.einsum("bqn,bnd->bqd", att, m.value(h)).reshape(B, -1)
            if self.bottleneck is not None:
                pooled = self.code(pooled)
            return pooled, att.mean(1)

        def forward(self, dense: dict, b56_rows=None):
            z, att = self.encode(dense, b56_rows)
            return self.base.head(z).squeeze(-1), att

    return Variant()


# ====================================================================== state (built once, shared by forked workers)

class G:
    store = None          # cg.Store (G1 graph rows; rows equal the M1c cache rows)
    b56 = None            # [rows, 56] float32 Builder-56 of every store row, part 1's standardisation
    stats = None          # graph input normalisation (train rows)
    val_rows = test_rows = None
    val_g = test_g = None
    val_y = test_y = None
    base_r3 = None        # the fixed R3 game subset (train game indices)
    train_cfg: dict = {}


def per_game_subsample(rows: np.ndarray, g: np.ndarray, per_game: int, rng) -> np.ndarray:
    """Positions into ``rows``: up to ``per_game`` random rows of each game (sorted)."""
    keep = []
    for game in np.unique(g):
        idx = np.flatnonzero(g == game)
        keep.append(rng.permutation(idx)[:per_game])
    return np.sort(np.concatenate(keep))


def attach_graph_rows(evalb: dict, prepared, mean: np.ndarray, std: np.ndarray) -> list[str]:
    """Add ``graph_idx`` / ``graph_table`` to part 1's eval-bank arms: part 1 row k of position i = the
    Prepared row of the same stored afterstate (bank row order). Checks candidate, weight and Builder-56."""
    checks = []
    for arm, d in evalb["arms"].items():
        idx = np.empty(len(d["pos"]), np.int64)
        for i, p in enumerate(evalb["positions"]):
            ours = np.flatnonzero(d["pos"] == i)
            lo, hi = prepared.start[i], prepared.start[i + 1]
            order = lo + np.argsort(prepared.bank_row[lo:hi], kind="stable")
            if len(order) != len(ours):
                raise AssertionError(f"position {i} ({arm}): {len(order)} graph rows vs {len(ours)} part-1 rows")
            idx[ours] = order
            if not np.array_equal(d["cand"][ours], p["cand_start"] + prepared.cand[order]):
                raise AssertionError(f"position {i} ({arm}): candidates differ")
        if not np.allclose(d["weight"], prepared.weight[idx].astype(np.float64), atol=1e-6):
            raise AssertionError(f"{arm}: weights differ")
        b56 = (prepared.b56[arm][idx] - mean) / std
        err = float(np.max(np.abs(b56 - d["b56"])))
        if err > 1e-4:
            raise AssertionError(f"{arm}: Builder-56 of the re-derived afterstates differs (max {err:.2e})")
        d["graph_idx"], d["graph_table"] = idx, prepared.tables[arm]
        checks.append(f"eval bank {arm}: {len(idx)} graph afterstate rows mapped onto part 1's rows "
                      f"(candidates and weights equal, Builder-56 max diff {err:.1e})")
    return checks


def load_graph_state(args, log) -> list[str]:
    import compression_pairwise_graph as pg
    rb.load_state(args.r, need_flat=False)
    t0 = time.time()
    G.store = store = cg.Store(args.data, m1c=args.m1c)
    for s in rb.SPLITS:
        if not np.array_equal(store.split[s].board, rb.State.bbb[f"board_{s}"]):
            raise AssertionError(f"{s}: graph store games differ from part 1's bbb games")
    mean, std = rb.State.bbb["b56_mean"], rb.State.bbb["b56_std"]
    raw = np.load(Path(args.m1c) / "cache" / "b56.npy")
    G.b56 = ((raw - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32)
    del raw
    torch = cg._torch(1)
    G.stats = cg.norm_stats(store.table, store.rows["train"], seed=0)
    rng = np.random.default_rng([SEED, 8])
    for s, per in (("val", args.val_per_game), ("test", args.test_per_game)):
        sp = store.split[s]
        keep = per_game_subsample(store.rows[s], sp.g, per, rng)
        setattr(G, f"{s}_rows", store.rows[s][keep])
        setattr(G, f"{s}_g", sp.g[keep])
        setattr(G, f"{s}_y", sp.y[keep])
    G.base_r3 = rb.sample_games_by_board(rb.State.bbb["board_train"], args.r3_games, np.random.default_rng([SEED, 6]))
    G.train_cfg = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "evals": args.evals}
    log(f"graph store {store.table.rows} rows, val/test subsample {len(G.val_rows)}/{len(G.test_rows)} rows, "
        f"R3 base {len(G.base_r3)} games ({time.time() - t0:.0f}s)")
    prepared = pg.Prepared(args.eval_bank, None, log)
    checks = attach_graph_rows(rb.State.banks["eval"], prepared, mean, std)
    return checks


# ====================================================================== fitted graph model

class GraphFit:
    def __init__(self, model):
        self.model = model

    def logits(self, rows: dict, chunk: int = 512) -> np.ndarray:
        """Per row logit: eval-bank arm rows (``graph_idx``/``graph_table``/``b56``) or store rows (``grow``)."""
        import torch
        if "graph_idx" in rows:
            table, idx = rows["graph_table"], rows["graph_idx"]
            b56 = np.asarray(rows["b56"], np.float32)
        else:
            table, idx = G.store.table, np.asarray(rows["grow"])
            b56 = None
        out = []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(idx), chunk):
                sel = idx[i:i + chunk]
                b = (b56[i:i + chunk] if b56 is not None else G.b56[sel]) if self.model.uses_b56 else None
                out.append(self.model(table.assemble(sel), b)[0].double().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def _fit_graph(spec: dict):
    def fit(train: rb.FitData, val: rb.FitData, cache: dict):
        torch = cg._torch(1)
        seed = int(cache.get("seed", 0))
        torch.manual_seed(seed)
        cfg = {**G.train_cfg, **cache.get("train_cfg", {})}
        keep = train.w > 0
        rows, y, w = np.asarray(train.X["grow"])[keep], train.y[keep], train.w[keep]
        model = make_variant(torch, G.store.topology, G.stats, **spec)
        fitted = GraphFit(model)
        yt = torch.from_numpy(y.astype(np.float32))

        def batch_fn(idx, rng):
            r = rows[idx]
            return model(G.store.table.assemble(r), G.b56[r] if model.uses_b56 else None)[0], yt[torch.from_numpy(idx)]

        vg = np.asarray(val.X["g"])
        vsplit = cb.Split(np.zeros((len(val.y), 0)), val.y, vg, np.zeros(len(val.y), np.int64),
                          np.zeros(int(vg.max()) + 1))
        info = ct.train_torch(model, batch_fn, len(rows),
                              lambda: rb.sigmoid(fitted.logits({"grow": val.X["grow"]})), vsplit,
                              steps=cfg["steps"], lr=cfg["lr"], batch=cfg["batch"], seed=seed,
                              eval_every=max(1, cfg["steps"] // cfg["evals"]), weights=w, log=lambda m: None)
        info["params"] = int(sum(p.numel() for p in model.parameters()))
        return fitted, info
    return fit


for _name, (_spec, _desc) in GRAPH_SPECS.items():
    rb.register_arm(rb.Arm(_name, _desc, "graph", _fit_graph(_spec)))


# ====================================================================== tasks

def task_seed(test: str, key: str, unit: int) -> int:
    k = 10 ** 6 if key in ("all", "boot") else int("".join(ch for ch in key if ch.isdigit()) or 0)
    return int(np.random.SeedSequence([SEED, 9, ("r1", "r3").index(test), k, unit]).generate_state(1)[0] % 2**31)


def make_tasks(args) -> list[dict]:
    board_of_game = rb.State.bbb["board_train"]
    arms = [a for a in args.arms.split(",") if a]
    graph = [a for a in arms if rb.ARMS[a].source == "graph"]
    flat = [a for a in arms if rb.ARMS[a].source != "graph"]
    units = []
    for n in [int(x) for x in args.r1_ns.split(",") if x]:
        full = n >= len(board_of_game)
        for r in range(1 if full else args.resamples):
            games = rb.sample_games_by_board(board_of_game, n, np.random.default_rng([SEED, 1, n, r]))
            units.append({"test": "r1", "unit": r, "key": "all" if full else str(n), "games": games.tolist()})
    for r in range(args.boots):
        units.append({"test": "r3", "unit": r, "key": f"boot{len(G.base_r3)}", "boot_seed": r})
    tasks = []
    for u in units:
        u = {**u, "regime": "turn_start", "seed": task_seed(u["test"], u["key"], u["unit"])}
        tasks += [{**u, "arms": [a]} for a in graph]
        if flat:
            tasks.append({**u, "arms": flat})
    return tasks


def task_id(task: dict) -> str:
    return f"{task['test']}|{task['key']}|{task['unit']}|{','.join(task['arms'])}"


def game_multiplicity(task: dict) -> np.ndarray:
    """Per train game: 1 for an R1 sample; board-bootstrap counts over the fixed R3 subset for R3."""
    board_of_game = rb.State.bbb["board_train"]
    mult = np.zeros(len(board_of_game))
    if task.get("games") is not None:
        mult[np.asarray(task["games"], np.int64)] = 1.0
    else:
        base = G.base_r3
        mult[base] = rb.board_multiplicity(board_of_game[base], np.random.default_rng([SEED, 7, task["boot_seed"]]))
    return mult


def graph_fitdata(split: str, mult: np.ndarray | None) -> rb.FitData:
    if split == "train":
        sp = G.store.split["train"]
        w = cb.game_weights(sp.g, sp.games)
        if mult is not None:
            w = w * mult[sp.g]
        return rb.FitData({"grow": G.store.rows["train"]}, sp.y, w)
    rows, g, y = getattr(G, f"{split}_rows"), getattr(G, f"{split}_g"), getattr(G, f"{split}_y")
    return rb.FitData({"grow": rows, "g": g}, y, cb.game_weights(g, int(g.max()) + 1))


def run_task(task: dict) -> dict:
    t0 = time.time()
    mult = game_multiplicity(task)
    evalb = rb.State.banks["eval"]
    out = {k: task[k] for k in ("test", "regime", "unit", "key")}
    out["arms"], out["id"] = {}, task_id(task)
    test_rows = {"grow": G.test_rows, "b56": G.b56[G.test_rows].astype(np.float64)}
    for name in task["arms"]:
        t1 = time.time()
        if rb.ARMS[name].source == "graph":
            train, val = graph_fitdata("train", mult), graph_fitdata("val", None)
        else:
            train, val = rb.bbb_fitdata("train", mult).compact(), rb.bbb_fitdata("val")
        fitted, info = rb.ARMS[name].fit(train, val, {"seed": task["seed"]})
        z = fitted.logits(test_rows)
        per = cb.per_game(cb.row_log_loss(rb.sigmoid(z), G.test_y), G.test_g, len(rb.State.bbb["board_test"]))
        graph = rb.ARMS[name].source == "graph"  # graph: train_torch's best val (game-weighted) loss, no re-predict
        res = {"info": info, "val_loss": info["val_loss"] if graph else rb.weighted_log_loss(fitted.logits(val.X),
                                                                                             val.y, val.w),
               "test_game_loss": [None if not np.isfinite(x) else float(x) for x in per],
               "picks": {ba: rb.picks_from_scores(evalb, rb.score_bank(fitted, evalb, ba, "prob")).tolist()
                         for ba in rb.BANK_ARMS},
               "seconds": round(time.time() - t1, 1),
               "train_games": int((mult > 0).sum()), "train_weight": float(mult.sum())}
        out["arms"][name] = res
    out["seconds"] = round(time.time() - t0, 1)
    out["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def merge_units(results: list[dict]) -> dict:
    """(unit, arm) results -> part 1's ``{test: [unit dicts with all arms]}``."""
    units: dict = {}
    for r in results:
        u = units.setdefault((r["test"], r["key"], r["unit"]),
                             {k: r[k] for k in ("test", "regime", "unit", "key")} | {"arms": {}})
        u["arms"].update(r["arms"])
    out: dict = {}
    for (test, _, _), u in sorted(units.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        out.setdefault(test, []).append(u)
    return out


def run_config(args) -> dict:
    """Everything that defines the fits (a resume must match it exactly)."""
    return {k: getattr(args, k) for k in ("arms", "r1_ns", "resamples", "boots", "r3_games", "steps", "batch", "lr",
                                          "evals", "val_per_game", "test_per_game")} | {
        "data": str(args.data), "m1c": str(args.m1c), "r": str(args.r), "eval_bank": str(args.eval_bank)}


def stage_run(args, log) -> None:
    checks = load_graph_state(args, log)
    for c in checks:
        log(c)
    path = args.out / "results.jsonl"
    all_tasks = make_tasks(args)
    config = run_config(args)
    previous = args.out / "checks.json"
    if path.exists() and previous.exists() and json.loads(previous.read_text()).get("config") != config:
        raise SystemExit(f"{args.out}: results.jsonl was produced with another configuration; use a new --out")
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    tasks = [t for t in all_tasks if task_id(t) not in done]
    tasks.sort(key=lambda t: (rb.ARMS[t["arms"][0]].source != "graph", t["arms"][0] == "g_depth1"))
    (args.out / "checks.json").write_text(json.dumps({"checks": checks, "train_cfg": G.train_cfg,
                                                      "r3_base_games": len(G.base_r3), "config": config,
                                                      "manifest": [task_id(t) for t in all_tasks]}, indent=1))
    log(f"run: {len(tasks)} tasks ({len(done)} already done) on {args.workers} workers, train {G.train_cfg}")
    t0 = time.time()
    if args.workers <= 1:
        it = map(run_task, tasks)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(args.workers)
        it = pool.imap_unordered(run_task, tasks, chunksize=1)
    with path.open("a") as f:
        for k, res in enumerate(it, 1):
            f.write(json.dumps(res, allow_nan=False, default=rb._jsonable) + "\n")
            f.flush()
            log(f"  {k}/{len(tasks)} {res['id']} {res['seconds']:.0f}s (rss {res['rss_mb']:.0f} MB, "
                f"{time.time() - t0:.0f}s elapsed)")
    if pool is not None:
        pool.close()
        pool.join()
    peak = {"seconds": round(time.time() - t0, 1),
            "main_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "children_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
    (args.out / "peak-run.json").write_text(json.dumps(peak))
    log(f"run done in {peak['seconds']:.0f}s; peak RSS main {peak['main_mb']:.0f} MB, largest worker "
        f"{peak['children_mb']:.0f} MB")


# ====================================================================== report

def combined_verdicts(V: dict, pairs) -> dict:
    """Per pair: tallies summed over R1 (sd), R3 (agreement, sd, p5) and R4 (CVaR10, tail, regret)."""
    out = {}
    for a, b in pairs:
        p = f"{a} - {b}"
        tally = {k: 0 for k in ("better", "worse", "equal", "mean_equal", "mean_better", "mean_worse", "conditions")}
        for test in ("r1", "r3", "r4"):
            for k in tally:
                tally[k] += V.get(test, {}).get(p, {}).get(k, 0)
        if tally["conditions"]:
            out[p] = {**tally, "verdict": rb.verdict_of(tally)}
    return out


def write_report(out: Path, r: dict) -> None:
    A, V, C = r["analysis"], r["verdicts"], r["combined"]
    arms = r["arms"]
    f, ci = rb._fmt, rb._ci
    r3key = next(k for k in A.get("r3", {}) if not k.startswith("_"))
    boots = A["r3"][r3key]["arms"][arms[0]]["units"]
    L = ["# State compression R (part 2): robustness of structural compression in the graph model (base)", "",
         "**Development data, exploratory.** Eval bank: 100 positions × 64 paired continuations (as part 1). "
         "Turn-start training on bbb train games (part 1's split and samples). Δwin = pick value minus Builder's "
         "pick; CIs = 95% bootstrap over eval boards, conditional on the fits.", "",
         f"- Graph fits: fixed budget for every graph arm, {r['train_cfg']['steps']} steps × batch "
         f"{r['train_cfg']['batch']} (≈ {r['train_cfg']['steps'] * r['train_cfg']['batch'] / 740_000:.0%} of G1's "
         "row samples), lr 1e-3 cosine, AdamW, best of "
         f"{r['train_cfg']['evals']} val checks on a per-game val subsample; 1 torch thread per fit. So these "
         "graph models are UNDER-TRAINED relative to G1; every graph arm gets the same budget.",
         "- Flat arms `pls_d2` / `logit_56`: part 1's fitters on the same games / multiplicities (matched).",
         f"- R3: {boots} retrains, each a board bootstrap of one fixed subset of {r['r3_games']} train games; graph "
         "retrains also draw a new init and batch order (retraining noise includes optimisation).",
         "- R2 (label noise / pairwise fine-tune) **not run** for graph arms: G3 showed pairwise fine-tuning of the "
         "graph needs minutes per fit at 3 threads; 6 arms × 3 seeds × 2 bank arms did not fit the 3 h budget "
         "next to R1/R3.", "",
         "## Arms", "", cb._table([[a, r["arm_descriptions"][a]] for a in arms], ["arm", "what"]), "",
         "## Checks", ""] + [f"- {c}" for c in r["checks"]] + [""]
    for ba in rb.BANK_ARMS:
        g = A["r3"][f"turn_start|{ba}|{r3key.split('|')[-1]}"]
        rows = [[a] + [ci(g["arms"][a][k], g["arms"][a]["ci"][k], 3, s) for k, s in
                       (("mean", True), ("sd", False), ("p5", True), ("agreement", False), ("cvar10", False),
                        ("regret", False))] for a in arms if a in g["arms"]]
        L += [f"## Headline: R3/R4 at {r['r3_games']} games, {ba} arm", "",
              cb._table(rows, ["arm", "Δwin mean", "sd", "p5", "agreement", "CVaR10 regret", "mean regret"]), ""]
    L += ["## R1 — sample size (Δwin mean ± sd across resamples; test log loss)", ""]
    keys = sorted({g["key"] for k, g in A["r1"].items() if not k.startswith("_") and "|test_loss|" not in k},
                  key=lambda s: (s == "all", int(s) if s != "all" else 0))
    for ba in rb.BANK_ARMS:
        rows = []
        for a in arms:
            row = [a]
            for key in keys:
                x = A["r1"][f"turn_start|{ba}|{key}"]["arms"].get(a)
                row.append("—" if x is None else f"{x['mean']:+.3f} ± {x['sd']:.3f}")
            rows.append(row)
        L += [f"### Δwin, {ba} arm", "", cb._table(rows, ["arm"] + [f"n={k}" for k in keys]), ""]
    rows = []
    for a in arms:
        row = [a]
        for key in keys:
            x = A["r1"][f"turn_start|test_loss|{key}"]["arms"].get(a)
            row.append("—" if x is None else f"{x['mean']:.4f} ± {x['sd']:.4f}")
        rows.append(row)
    L += ["### Test log loss (per-game subsample of test rows, same rows for all arms)", "",
          cb._table(rows, ["arm"] + [f"n={k}" for k in keys]), ""]
    L += ["## Primary comparisons (first − second; first = more compressed, or with the Builder-56 prior)", ""]
    for ba in rb.BANK_ARMS:
        g = A["r3"][f"turn_start|{ba}|{r3key.split('|')[-1]}"]
        rows = [[p] + [ci(v[m]["diff"], v[m]["ci"]) for m in ("mean", "sd", "p5", "agreement", "cvar10")]
                for p, v in g["paired"].items()]
        L += [f"### R3/R4 paired, {ba} arm", "",
              cb._table(rows, ["pair", "Δwin mean", "sd", "p5", "agreement", "CVaR10"]), ""]
    rows = []
    for key in keys:
        if key == "all":
            continue
        g = A["r1"][f"turn_start|projected|{key}"]
        for p, v in g["paired"].items():
            rows.append([key, p, ci(v["mean"]["diff"], v["mean"]["ci"]), ci(v["sd"]["diff"], v["sd"]["ci"])])
    L += ["### R1 paired (projected arm)", "", cb._table(rows, ["n", "pair", "Δwin mean diff", "sd diff"]), ""]
    L += ["## Verdicts", "",
          "Part 1's rule (`compression_robustness.verdicts`): per test, conditions = bank arm × n (R1: n ∈ {100, 400}) "
          "or bank arm (R3/R4); checks = R1 sd; R3 agreement, sd, p5; R4 CVaR10, tail fraction, mean regret. "
          "**supported** = first arm favoured (CI excl. 0) in more checks than the second and in ≥ 25% of checks, "
          "with its mean Δwin never worse; **refuted** = mirror; else **inconclusive**. `overall` sums R1+R3+R4.", ""]
    rows = []
    for a, b in PAIRS:
        p = f"{a} - {b}"
        cells = []
        for test in ("r1", "r3", "r4"):
            v = V.get(test, {}).get(p)
            cells.append("—" if v is None else f"{v['verdict']} ({v['better']}/{v['equal']}/{v['worse']}; "
                                               f"mean {v['mean_better']}/{v['mean_equal']}/{v['mean_worse']})")
        c = C.get(p)
        rows.append([p + (" *" if (a, b) in PRIMARY else "")] + cells
                    + ["—" if c is None else f"**{c['verdict']}**"])
    L += [cb._table(rows, ["pair (* primary)", "R1", "R3", "R4", "overall"]), "",
          "Cells: verdict (stability better/equal/worse; mean Δwin better/equal/worse).", "",
          "## Caveats", "",
          "- Development data; exploratory. CIs condition on the fits; R1 sd uses 3 resamples (noisy).",
          "- Graph arms are trained on a fixed, reduced budget; their retrain spread includes init/SGD noise, which "
          "the flat (convex) arms do not have. That is part of what a graph retrain costs, but it means graph "
          "stability is measured at this budget only.",
          f"- Wall time {r['wall_seconds'] / 60:.1f} min (run); peak RSS main {r['peak']['main_mb']:.0f} MB, "
          f"largest worker {r['peak']['children_mb']:.0f} MB.", "", "## Rerun", "", "```",
          r.get("run_command", ""), r["command"], "```", ""]
    (out / "REPORT.md").write_text("\n".join(L))


def stage_report(args, log) -> None:
    rb.load_state(args.r, need_flat=False)
    lines = [json.loads(x) for x in (args.out / "results.jsonl").read_text().splitlines() if x.strip()]
    checks_blob = json.loads((args.out / "checks.json").read_text())
    missing = sorted(set(checks_blob["manifest"]) - {x["id"] for x in lines})
    if missing:
        raise SystemExit(f"{len(missing)} scheduled tasks have no result (run not finished), e.g. {missing[:3]}")
    lines = [x for x in lines if x["id"] in set(checks_blob["manifest"])]
    results = merge_units(lines)
    arms = [a for a in (*GRAPH_SPECS, *FLAT_ARMS) if any(a in u["arms"] for st in results.values() for u in st)]
    pairs = [(a, b) for a, b in PAIRS if a in arms and b in arms]
    analysis = rb.analyse(results, args.rounds, log, pairs=pairs)
    V = rb.verdicts(analysis, pairs=pairs, r1_keys=R1_KEYS)
    checks = list(checks_blob["checks"])
    # reproduction: flat R1 fits equal part 1's (same sample seeds and fitters)
    p1 = args.r / "stages" / "r1.json"
    if p1.exists():
        ref = {(u["key"], u["unit"]): u for u in json.loads(p1.read_text())["results"]}
        same = total = 0
        for u in results.get("r1", []):
            v = ref.get((u["key"], u["unit"]))
            for a in FLAT_ARMS:
                if v is not None and a in u["arms"] and a in v["arms"]:
                    total += 1
                    same += u["arms"][a]["picks"] == v["arms"][a]["picks"]
        checks.append(f"Flat R1 fits reproduce part 1's picks in {same}/{total} (arm, sample) fits")
    peak = json.loads((args.out / "peak-run.json").read_text()) if (args.out / "peak-run.json").exists() else {}
    report = {"command": "python scripts/compression_robustness_graph.py " + " ".join(sys.argv[1:]),
              "run_command": (args.out / "run-command.txt").read_text().strip()
              if (args.out / "run-command.txt").exists() else "",
              "arms": arms, "arm_descriptions": {a: rb.ARMS[a].description for a in arms},
              "train_cfg": checks_blob["train_cfg"], "r3_games": checks_blob["r3_base_games"],
              "checks": checks, "analysis": rb._strip(analysis), "verdicts": V,
              "combined": combined_verdicts(V, pairs), "rounds": args.rounds,
              "wall_seconds": peak.get("seconds", 0.0), "peak": {"main_mb": peak.get("main_mb", 0),
                                                                  "children_mb": peak.get("children_mb", 0)},
              "fit_seconds": {a: float(np.mean([x["arms"][a]["seconds"] for x in lines if a in x["arms"]]))
                              for a in arms}}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False, default=rb._jsonable))
    write_report(args.out, report)
    log(f"wrote {args.out / 'REPORT.md'}")


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r", type=Path, default=WORK / "r", help="part 1 output (caches, stages/r1.json)")
    parser.add_argument("--data", type=Path, default=WORK / "g1" / "data")
    parser.add_argument("--m1c", type=Path, default=WORK / "m1c")
    parser.add_argument("--eval-bank", type=Path, default=WORK / "bank" / "base-p100-n64")
    parser.add_argument("--arms", default=",".join((*GRAPH_SPECS, *FLAT_ARMS)))
    parser.add_argument("--r1-ns", default="100,400,100000")
    parser.add_argument("--resamples", type=int, default=3)
    parser.add_argument("--boots", type=int, default=10)
    parser.add_argument("--r3-games", type=int, default=800)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--evals", type=int, default=4)
    parser.add_argument("--val-per-game", type=int, default=8)
    parser.add_argument("--test-per-game", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    unknown = [a for a in args.arms.split(",") if a and a not in (*GRAPH_SPECS, *FLAT_ARMS)]
    if unknown:
        parser.error(f"unknown arms {unknown}")
    log = cg.Logger(args.out / "run.log")
    command = "python scripts/compression_robustness_graph.py " + " ".join(argv if argv is not None else sys.argv[1:])
    log(f"start: {command}")
    if args.stage == "run":
        (args.out / "run-command.txt").write_text(command + "\n")
        stage_run(args, log)
    else:
        stage_report(args, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
