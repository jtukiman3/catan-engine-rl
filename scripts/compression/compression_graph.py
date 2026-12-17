#!/usr/bin/env python3
"""State-compression milestone G1: a small graph attention network over state graphs (base bbb).

Graphs come from ``state_graph`` (hex / vertex / EDGE / player / global nodes;
see that module for the relations) via ``extract_state_graphs.py``. The model is
pure torch: per-type input projection + categorical embeddings + node-type
embedding, ``layers`` GAT-style blocks (multi-head dot-product attention over
incoming neighbours, relation-specific key/value offsets, softmax per
destination with scatter max / index_add, pre-norm residual + FFN), then
attention pooling with learned queries over all nodes -> win probability.

Rows, split (board % 10: 8 val, 9 test), stage cut points, game-weighted log
loss and board bootstrap are those of M1c (``compression_tokens``); rows are
asserted equal to the M1c cache (keys and labels) so predictions pair row by
row with the M1c set transformer and HGB-56. Development data: exploratory.

    train  --data ../g1/data --out ../g1 --seed S [--minutes M]   # one seed -> models/graph-sS.pt, preds-graph-sS.npz
    report --data ../g1/data --out ../g1 --m1c ../m1c             # metrics, CIs, attention -> REPORT.md, report.json

``score_views(views, seat)`` scores views with the saved models (mean over seeds).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402

SPLITS = ("train", "val", "test")
STAGES = cb.STAGES
DEFAULT_MODELS = ROOT.parent / "g1" / "models"
CONFIG = {"dim": 64, "layers": 3, "heads": 4, "queries": 2, "ff": 128, "dropout": 0.0}


def _torch(threads: int = 3):
    import torch
    torch.set_num_threads(threads)
    return torch


# ====================================================================== data

class Store:
    """The compact graph corpus in memory (a few hundred MB for base bbb) plus split bookkeeping."""

    def __init__(self, data_dir: Path, *, m1c: Path | None = None, train_games: int | None = None, seed: int = 0):
        data_dir = Path(data_dir)
        summary = json.loads((data_dir / "extract.json").read_text())
        if summary["status"] != "completed":
            raise SystemExit(f"{data_dir}: extraction {summary['status']}")
        parts, keys, won, games = [], [], [], []
        for name in summary["chunk_files"]:
            path = data_dir / "graphs" / name
            manifest = json.loads(path.with_suffix(".json").read_text())
            with np.load(path) as z:
                parts.append({k: z[k] for k in sg.GraphTable.ARRAYS})
                keys.append(z["keys"])
                won.append(z["won"])
                if len(z["static_hex"]) != len(manifest["games"]):
                    raise AssertionError(f"{name}: games differ from its manifest")
            games += manifest["games"]
        topology_info = json.loads((data_dir / "topology.json").read_text())
        self.topology = reference_topology(summary["rules"])
        if self.topology.signature() != topology_info["signature"]:
            raise SystemExit("store topology differs from the reference topology for these rules")
        self.table = sg.GraphTable(self.topology, sg.concat_arrays(parts))
        self.keys = np.concatenate(keys)
        self.won = np.concatenate(won).astype(np.float64)
        self.games = games
        game = self.table.a["game"].astype(np.int64)  # one static block per game, in game order
        board_of_game = np.array([g["board_index"] for g in games])
        if not np.array_equal(self.keys[:, 4], board_of_game[game]):
            raise AssertionError("row board differs from its game's board")
        if m1c is not None:
            m_keys = np.load(Path(m1c) / "cache" / "keys.npy", mmap_mode="r")
            m_won = np.load(Path(m1c) / "cache" / "won.npy", mmap_mode="r")
            if not (np.array_equal(np.asarray(m_keys), self.keys) and np.array_equal(np.asarray(m_won), self.won)):
                raise SystemExit("graph rows do not equal the M1c cache rows (keys / labels)")
        split_game = np.where(board_of_game % 10 == 8, 1, np.where(board_of_game % 10 == 9, 2, 0))
        keep = {s: np.flatnonzero(split_game == i) for i, s in enumerate(SPLITS)}
        if train_games is not None and train_games < len(keep["train"]):
            keep["train"] = np.sort(np.random.default_rng(seed).choice(keep["train"], train_games, replace=False))
        players = int(summary["rules"]["players"])
        rounds = self.keys[:, 0] // players
        self.rows, self.split = {}, {}
        for s in SPLITS:
            remap = np.full(len(games), -1)
            remap[keep[s]] = np.arange(len(keep[s]))
            idx = np.flatnonzero(remap[game] >= 0)
            self.rows[s] = idx
            self.split[s] = cb.Split(np.zeros((len(idx), 0)), self.won[idx], remap[game[idx]], rounds[idx],
                                     board_of_game[keep[s]])
        self.cuts = cb.stage_cutpoints(self.split["train"].rounds)

    def stage(self, s: str) -> np.ndarray:
        return cb.stage_of(self.split[s].rounds, self.cuts)

    def nbytes(self) -> int:
        return int(sum(v.nbytes for v in self.table.a.values()))


def reference_topology(rules: dict) -> sg.Topology:
    from catan_engine.headless import make_env
    env = make_env(rules["scenario"], rules["players"], cities_knights=rules.get("cities_knights", False),
                   domestic_trade=rules.get("domestic_trade", True), max_steps=100)
    env.reset(seed=0)
    return sg.Topology.from_view(env.observe(0)["view"])


def norm_stats(table: sg.GraphTable, rows: np.ndarray, *, sample: int = 20_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(rows, min(sample, len(rows)), replace=False))
    dense = table.assemble(pick)
    out = {}
    for t, x in dense.items():
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        sd = flat.std(0)
        out[t] = (flat.mean(0).astype(np.float32), np.where(sd > 0, sd, 1.0).astype(np.float32))
    return out


# ====================================================================== model

def make_model(torch, topology: sg.Topology, stats: dict, *, dim=64, layers=3, heads=4, queries=2, ff=128,
               dropout=0.05):
    nn = torch.nn
    F = torch.nn.functional

    class GATLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
            self.rel_k = nn.Embedding(len(sg.RELATIONS), dim)
            self.rel_v = nn.Embedding(len(sg.RELATIONS), dim)
            self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        def forward(self, h, src, dst, rel):
            """h [B, N, dim]; src/dst/rel [E] of ONE graph (every graph in the batch shares the topology)."""
            B, N, H, dh = h.shape[0], h.shape[1], heads, dim // heads
            E = src.shape[0]
            x = self.ln1(h)
            q = self.q(x).index_select(1, dst).view(B, E, H, dh)
            k = (self.k(x).index_select(1, src) + self.rel_k.weight.index_select(0, rel)).view(B, E, H, dh)
            v = (self.v(x).index_select(1, src) + self.rel_v.weight.index_select(0, rel)).view(B, E, H, dh)
            s = (q * k).sum(-1) / dh ** 0.5                                  # [B, E, H]
            idx = dst[None, :, None].expand(B, E, H)
            m = s.new_full((B, N, H), float("-inf")).scatter_reduce(1, idx, s.detach(), "amax", include_self=True)
            e = (s - m.index_select(1, dst)).exp()
            den = s.new_zeros((B, N, H)).index_add(1, dst, e)
            a = e / den.index_select(1, dst)
            agg = h.new_zeros((B, N, H, dh)).index_add(1, dst, a[..., None] * v)
            # the global node (last): attends densely over every node; every other node also gets its value
            g = x[:, -1]                                                      # [B, dim]
            kg = self.k(x) + self.rel_k.weight[sg.REL["board>global"]]
            vg = self.v(x) + self.rel_v.weight[sg.REL["board>global"]]
            sg_ = torch.einsum("bhd,bnhd->bhn", self.q(g).view(B, H, dh), kg.view(B, N, H, dh)) / dh ** 0.5
            ag = sg_.softmax(-1)
            agg[:, -1] = torch.einsum("bhn,bnhd->bhd", ag, vg.view(B, N, H, dh))
            agg[:, :-1] += (self.v(g) + self.rel_v.weight[sg.REL["global>board"]]).view(B, 1, H, dh)
            h = h + self.drop(self.o(agg.reshape(B, N, dim)))
            return h + self.drop(self.ff(self.ln2(h)))

    class GraphNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.counts = topology.counts
            self.N = topology.nodes
            self.cat_cols = {t: [(sg.DENSE_FIELDS[t].index(c), card) for c, card in sg.CATEGORICAL[t].items()]
                             for t in sg.NODE_TYPES}
            self.num = nn.ModuleDict({t: nn.Linear(len(sg.DENSE_FIELDS[t]), dim) for t in sg.NODE_TYPES})
            self.emb = nn.ModuleDict({f"{t}_{j}": nn.Embedding(card, dim)
                                      for t in sg.NODE_TYPES for j, card in self.cat_cols[t]})
            self.type_emb = nn.Embedding(len(sg.NODE_TYPES), dim)
            self.layers = nn.ModuleList(GATLayer() for _ in range(layers))
            self.norm = nn.LayerNorm(dim)
            self.query = nn.Parameter(torch.randn(queries, dim) / dim ** 0.5)
            self.key, self.value = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.head = nn.Sequential(nn.Linear(queries * dim, 128), nn.GELU(), nn.Linear(128, 1))
            for t in sg.NODE_TYPES:
                self.register_buffer(f"mean_{t}", torch.from_numpy(stats[t][0]))
                self.register_buffer(f"std_{t}", torch.from_numpy(stats[t][1]))
            # message-passing edges: the local ones; the global node is handled densely in each layer and
            # self loops are covered by the residual stream
            dense = [sg.REL[r] for r in ("global>board", "board>global", "player>global", "global>player", "self")]
            local = ~np.isin(topology.rel, dense)
            if topology.node_type[-1] != sg.NODE_TYPE_IDS["global"]:
                raise AssertionError("the global node must be last")
            self.register_buffer("src", torch.from_numpy(topology.src[local].astype(np.int64)))
            self.register_buffer("dst", torch.from_numpy(topology.dst[local].astype(np.int64)))
            self.register_buffer("rel", torch.from_numpy(topology.rel[local].astype(np.int64)))
            self.register_buffer("ntype", torch.from_numpy(topology.node_type.astype(np.int64)))

        def forward(self, dense: dict):
            """dense: type -> int16 numpy/torch [B, N_type, C_type] (``GraphTable.assemble``)."""
            parts = []
            for t in sg.NODE_TYPES:
                raw = torch.as_tensor(dense[t])
                x = (raw.float() - getattr(self, f"mean_{t}")) / getattr(self, f"std_{t}")
                h = self.num[t](x)
                for j, card in self.cat_cols[t]:
                    h = h + self.emb[f"{t}_{j}"](raw[..., j].long().clamp(0, card - 1))
                parts.append(h)
            h = torch.cat(parts, 1)
            B = h.shape[0]
            h = h + self.type_emb(self.ntype)[None]
            for layer in self.layers:
                h = layer(h, self.src, self.dst, self.rel)
            h = self.norm(h)
            scores = torch.einsum("qd,bnd->bqn", self.query, self.key(h)) / dim ** 0.5
            att = scores.softmax(-1)
            pooled = torch.einsum("bqn,bnd->bqd", att, self.value(h)).reshape(B, -1)
            return self.head(pooled).squeeze(-1), att.mean(1)

    return GraphNet()


def predict(torch, model, table: sg.GraphTable, rows: np.ndarray, *, chunk: int = 1024, want_att: bool = False):
    probs, atts = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), chunk):
            logit, att = model(table.assemble(rows[i:i + chunk]))
            probs.append(torch.sigmoid(logit).double().numpy())
            if want_att:
                atts.append(att.numpy().astype(np.float32))
    p = np.concatenate(probs) if probs else np.zeros(0)
    return (p, np.concatenate(atts)) if want_att else p


def train_model(torch, model, table, y, train_rows, weights, val_rows, val_split, *, steps, lr, batch, seed,
                eval_every, seconds=None, log=print, label=""):
    """Weighted BCE, AdamW + cosine; keeps the best val (game-weighted log loss) state (as M1c ``train_torch``)."""
    import compression_tokens as ct
    yt = torch.from_numpy(np.asarray(y, np.float32))

    def batch_fn(idx, rng):
        return model(table.assemble(train_rows[idx]))[0], yt[torch.from_numpy(idx)]

    return ct.train_torch(model, batch_fn, len(train_rows), lambda: predict(torch, model, table, val_rows),
                          val_split, steps=steps, lr=lr, batch=batch, seed=seed, eval_every=eval_every,
                          weights=weights, log=log, label=label, seconds=seconds)


def save_model(path: Path, model, topology: sg.Topology, config: dict, extra: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config, "topology": topology.to_dict(),
                "graph_version": sg.GRAPH_VERSION, "dense_fields": sg.DENSE_FIELDS, **extra}, path)


def load_model(torch, path: Path):
    blob = torch.load(path, weights_only=False)
    if blob["graph_version"] != sg.GRAPH_VERSION or blob["dense_fields"] != sg.DENSE_FIELDS:
        raise ValueError(f"{path}: saved for another graph encoding")
    topology = sg.Topology.from_dict(blob["topology"])
    zero = {t: (np.zeros(len(sg.DENSE_FIELDS[t]), np.float32), np.ones(len(sg.DENSE_FIELDS[t]), np.float32))
            for t in sg.NODE_TYPES}
    model = make_model(torch, topology, zero, **blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, topology


_LOADED: dict = {}


def score_views(views: list[dict], seat: int, models: list[Path] | Path | None = None) -> np.ndarray:
    """Win probability of ``seat`` for each of its own views (mean over the saved seed models).

    ``views`` are ``env.observe(seat)["view"]`` dicts of one rule set (base 3p for the G1 models);
    ``models`` is a list of .pt files or a directory (default ``work/.../g1/models``).
    """
    torch = _torch(int(os.environ.get("OMP_NUM_THREADS", "3")))
    if not views:
        return np.zeros(0)
    if any(v["you"]["id"] != seat for v in views):
        raise ValueError("every view must be the given seat's own view")
    if models is None or isinstance(models, (str, Path)):
        directory = Path(models) if models is not None else DEFAULT_MODELS
        models = sorted(directory.glob("graph-s*.pt"))
    if not models:
        raise FileNotFoundError("no graph models found")
    total = np.zeros(len(views))
    for path in models:
        key = str(Path(path).resolve())
        if key not in _LOADED:
            _LOADED[key] = load_model(torch, Path(path))
        model, topology = _LOADED[key]
        if sg.Topology.from_view(views[0]).signature() != topology.signature():
            raise ValueError(f"views do not match the topology the model was trained on ({path})")
        table = sg.table_from_views(views, topology)
        total += predict(torch, model, table, np.arange(len(views)))
    return total / len(models)


# ====================================================================== stages

class Logger:
    def __init__(self, path: Path | None):
        self.file = path.open("a") if path else None

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()


def stage_train(data_dir: Path, out: Path, *, m1c: Path | None, seed: int, data_seed: int, train_games: int | None,
                minutes: float, max_steps: int, batch: int, lr: float, eval_every: int, log) -> dict:
    torch = _torch(3)
    torch.manual_seed(seed)
    t0 = time.time()
    store = Store(data_dir, m1c=m1c, train_games=train_games, seed=data_seed)
    log(f"store: {store.table.rows} rows, {len(store.games)} games, {store.nbytes() / 2**20:.0f} MB in memory, "
        f"rows {dict((s, len(store.rows[s])) for s in SPLITS)}, loaded {time.time() - t0:.0f}s")
    stats = norm_stats(store.table, store.rows["train"], seed=seed)
    model = make_model(torch, store.topology, stats, **CONFIG)
    tr, va = store.split["train"], store.split["val"]
    info = {"seed": seed, "config": CONFIG, "params": int(sum(p.numel() for p in model.parameters())),
            "games": {s: store.split[s].games for s in SPLITS}, "rows": {s: len(store.rows[s]) for s in SPLITS},
            "store_mb": store.nbytes() / 2**20, "nodes": store.topology.counts, "edges": int(len(store.topology.src))}
    fit = train_model(torch, model, store.table, tr.y, store.rows["train"], cb.game_weights(tr.g, tr.games),
                      store.rows["val"], va, steps=max_steps, lr=lr, batch=batch, seed=seed, eval_every=eval_every,
                      seconds=minutes * 60, log=log, label=f"graph s{seed}")
    info["fit"] = fit
    preds, atts = {}, {}
    for s in ("val", "test"):
        preds[s], atts[s] = predict(torch, model, store.table, store.rows[s], want_att=True)
    info["val_loss"] = cb.game_loss(preds["val"], va)
    out.mkdir(parents=True, exist_ok=True)
    save_model(out / "models" / f"graph-s{seed}.pt", model, store.topology, CONFIG,
               {"val_loss": info["val_loss"], "fit": fit, "data_dir": str(data_dir)})
    np.savez_compressed(out / f"preds-graph-s{seed}.npz", **{f"graph@s{seed}|{s}": preds[s].astype(np.float32)
                                                             for s in preds})
    np.save(out / f"att-val-s{seed}.npy", atts["val"].astype(np.float16))
    (out / f"info-graph-s{seed}.json").write_text(json.dumps(info, indent=1, default=float))
    log(f"seed {seed}: val {info['val_loss']:.5f}, done {time.time() - t0:.0f}s")
    return info


def attention_stats(store: Store, att: np.ndarray) -> dict:
    """Readout attention mass on val rows by node type / category and stage, plus concentration."""
    rows = store.rows["val"]
    stage = store.stage("val")
    top = store.topology
    off, cnt, N = top.offsets, top.counts, top.nodes
    dense = {t: [] for t in ("hex", "vertex", "edge")}
    for i in range(0, len(rows), 8192):
        d = store.table.assemble(rows[i:i + 8192])
        for t in dense:
            dense[t].append(d[t])
    dense = {t: np.concatenate(v) for t, v in dense.items()}
    att = att.astype(np.float64)
    att /= att.sum(1, keepdims=True)
    cats: dict[str, np.ndarray] = {}

    def block(t, mask_t):  # [rows, N] mask from a per-type mask [rows, N_t]
        m = np.zeros((len(rows), N), bool)
        m[:, off[t]:off[t] + cnt[t]] = mask_t
        return m

    for t in sg.NODE_TYPES:
        cats[f"type:{t}"] = block(t, np.ones((len(rows), cnt[t]), bool))
    hf = {n: i for i, n in enumerate(sg.DENSE_FIELDS["hex"])}
    pips = dense["hex"][:, :, hf["pips"]]
    for lo, hi, label in ((0, 0, "0 (desert)"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 5, "5 (6/8)")):
        cats[f"hex pips {label}"] = block("hex", (pips >= lo) & (pips <= hi))
    cats["hex with robber"] = block("hex", dense["hex"][:, :, hf["robber"]] > 0)
    vf = {n: i for i, n in enumerate(sg.DENSE_FIELDS["vertex"])}
    vown, vkind = dense["vertex"][:, :, vf["owner"]], dense["vertex"][:, :, vf["kind"]]
    cats["vertex empty"] = block("vertex", vown == 0)
    for kind, code in (("settlement", 1), ("city", 2)):
        cats[f"vertex r0 {kind}"] = block("vertex", (vown == 1) & (vkind == code))
        cats[f"vertex opp {kind}"] = block("vertex", (vown > 1) & (vkind == code))
    cats["vertex port (empty)"] = block("vertex", (vown == 0) & (dense["vertex"][:, :, vf["port"]] > 0))
    ef = {n: i for i, n in enumerate(sg.DENSE_FIELDS["edge"])}
    eown = dense["edge"][:, :, ef["owner"]]
    cats["edge empty"] = block("edge", eown == 0)
    cats["edge road r0"] = block("edge", eown == 1)
    cats["edge road opp"] = block("edge", eown > 1)
    for r in range(top.players):
        m = np.zeros((len(rows), cnt["player"]), bool)
        m[:, r] = True
        cats[f"player r{r}"] = block("player", m)
    uniform = 1.0 / N
    ent = -(att * np.log(np.clip(att, 1e-12, None))).sum(1)
    srt = -np.sort(-att, 1)
    out: dict = {"nodes": N}
    for s_index, s_name in [(-1, "all")] + list(enumerate(STAGES)):
        sel = np.ones(len(rows), bool) if s_index < 0 else stage == s_index
        a = att[sel]
        b = {"rows": int(sel.sum()),
             "entropy_norm": float(ent[sel].mean() / np.log(N)),
             "effective_nodes": float(np.exp(ent[sel]).mean()),
             "top5_mass": float(srt[sel, :5].sum(1).mean()), "top10_mass": float(srt[sel, :10].sum(1).mean()),
             "top20_mass": float(srt[sel, :20].sum(1).mean()),
             "max_over_uniform": float((srt[sel, 0] / uniform).mean())}
        for name, m in cats.items():
            ms = m[sel]
            count = ms.sum()
            b[name] = {"share": float((a * ms).sum(1).mean()),
                       "per_node": float((a / uniform)[ms].mean()) if count else None,
                       "nodes_per_row": float(ms.sum(1).mean())}
        out[s_name] = b
    return out


def stage_report(data_dir: Path, out: Path, *, m1c: Path, draws: int, seed: int, log) -> dict:
    store = Store(data_dir, m1c=m1c)
    val, test = store.split["val"], store.split["test"]
    st_val, st_test = store.stage("val"), store.stage("test")
    if tuple(store.cuts) != tuple(json.loads((Path(m1c) / "report.json").read_text())["cuts"]):
        raise AssertionError("stage cut points differ from M1c")
    preds: dict[str, dict] = {}

    def add(path: Path, keep) -> None:
        with np.load(path) as z:
            for k in z.files:
                m, s = k.split("|")
                if keep(m):
                    preds.setdefault(m, {})[s] = z[k].astype(np.float64)

    for p in sorted(out.glob("preds-graph-s*.npz")):
        add(p, lambda m: True)
    m1c = Path(m1c)
    sources = {"attn_full": m1c / "preds-attn-s*.npz", "hgb_56": m1c / "preds-flat.npz",
               "hgb_flat": m1c / "preds-flat.npz", "logit_56": m1c / "preds-flat.npz"}
    missing = []
    for name, pattern in sources.items():
        files = sorted(m1c.glob(Path(pattern).name))
        if not files:
            missing.append(name)
        for f in files:
            add(f, lambda m, name=name: m.split("@")[0] == name)
    for name in sources:
        if name not in {m.split("@")[0] for m in preds}:
            missing.append(name)
    groups: dict[str, list[str]] = {}
    for m in preds:
        groups.setdefault(m.split("@")[0], []).append(m)
    per_game, metrics = {}, {}
    for base, members in sorted(groups.items()):
        tests, stage_sets, vals = [], [], []
        for m in sorted(members):
            if len(preds[m]["test"]) != len(test.y) or len(preds[m]["val"]) != len(val.y):
                raise AssertionError(f"{m}: prediction length differs from the split")
            rl = cb.row_log_loss(preds[m]["test"], test.y)
            tests.append(cb.per_game(rl, test.g, test.games))
            stage_sets.append({s: cb.per_game(rl, test.g, test.games, st_test == i) for i, s in enumerate(STAGES)})
            vals.append(cb.game_loss(preds[m]["val"], val))
        mean_game = np.mean(tests, 0)
        mean_stage = {s: np.mean([g[s] for g in stage_sets], 0) for s in STAGES}
        per_game[base] = (mean_game, mean_stage)
        metrics[base] = {"seeds": len(members), "val": float(np.mean(vals)), "val_by_seed": vals,
                         "test": float(np.nanmean(mean_game)), "test_by_seed": [float(np.nanmean(t)) for t in tests],
                         "test_stage": {s: float(np.nanmean(v)) for s, v in mean_stage.items()},
                         "val_stage": {s: float(np.mean([cb.game_loss(preds[m]["val"], val, st_val == i)
                                                         for m in members])) for i, s in enumerate(STAGES)}}

    def diff(a, b):
        ga, sa = per_game[a]
        gb, sb = per_game[b]
        res = {"overall": cb.board_bootstrap(ga - gb, test.board, draws=draws, seed=seed)}
        for s in STAGES:
            res[s] = cb.board_bootstrap(sa[s] - sb[s], test.board, draws=draws, seed=seed)
        return res

    paired = {f"graph - {b}": diff("graph", b) for b in ("attn_full", "hgb_56", "hgb_flat", "logit_56")
              if "graph" in per_game and b in per_game}
    # val paired differences (descriptive; selection used val)
    val_diff = {}
    for b in ("attn_full", "hgb_56"):
        if "graph" in groups and b in groups:
            gv = np.mean([cb.per_game(cb.row_log_loss(preds[m]["val"], val.y), val.g, val.games)
                          for m in groups["graph"]], 0)
            bv = np.mean([cb.per_game(cb.row_log_loss(preds[m]["val"], val.y), val.g, val.games)
                          for m in groups[b]], 0)
            val_diff[f"graph - {b}"] = cb.board_bootstrap(gv - bv, val.board, draws=draws, seed=seed)
    attention = {}
    for p in sorted(out.glob("att-val-s*.npy")):
        attention[p.stem.split("-")[-1]] = attention_stats(store, np.load(p).astype(np.float32))
    infos = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("info-graph-s*.json"))}
    result = {"metrics": metrics, "paired_test": paired, "paired_val": val_diff, "attention": attention,
              "infos": infos, "missing_references": sorted(set(missing)), "cuts": list(store.cuts),
              "games": {s: store.split[s].games for s in SPLITS}, "rows": {s: len(store.rows[s]) for s in SPLITS},
              "store_mb_in_memory": store.nbytes() / 2**20, "draws": draws}
    (out / "report.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "report-tables.md").write_text(tables_markdown(result))
    log(f"wrote {out}/report.json and report-tables.md")
    return result


def tables_markdown(r: dict) -> str:
    f = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731
    ci = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"  # noqa: E731
    lines = ["| method | seeds | val | test (per seed) | early | mid | late |", "|---|---|---|---|---|---|---|"]
    for name in ("graph", "attn_full", "hgb_56", "hgb_flat", "logit_56"):
        m = r["metrics"].get(name)
        if m:
            seeds = "/".join(f"{x:.4f}" for x in m["test_by_seed"])
            lines.append(f"| {name} | {m['seeds']} | {f(m['val'])} | {f(m['test'])} ({seeds}) | "
                         + " | ".join(f(m["test_stage"][s]) for s in STAGES) + " |")
    lines += ["", "Paired per-game test log-loss difference (negative = graph better), 95% board bootstrap:", "",
              "| pair | overall | early | mid | late |", "|---|---|---|---|---|"]
    for name, d in r["paired_test"].items():
        lines.append(f"| {name} | {ci(d['overall'])} | " + " | ".join(ci(d[s]) for s in STAGES) + " |")
    for name, d in r["paired_val"].items():
        lines.append(f"| (val) {name} | {ci(d)} | | | |")
    for seed, att in r["attention"].items():
        lines += ["", f"Readout attention, val rows, {seed} ({att['nodes']} nodes; uniform = 1/{att['nodes']}):", "",
                  "| | all | early | mid | late |", "|---|---|---|---|---|"]
        for key in ("entropy_norm", "effective_nodes", "top5_mass", "top10_mass", "top20_mass", "max_over_uniform"):
            lines.append(f"| {key} | " + " | ".join(f"{att[s][key]:.3f}" for s in ("all",) + STAGES) + " |")
        lines += ["", "| category: share / per node vs uniform / nodes per row | all | early | mid | late |",
                  "|---|---|---|---|---|"]
        for cat in [k for k in att["all"] if isinstance(att["all"][k], dict)]:
            cells = []
            for s in ("all",) + STAGES:
                c = att[s][cat]
                per = "—" if c["per_node"] is None else f"{c['per_node']:.2f}"
                cells.append(f"{c['share']:.3f} / {per} / {c['nodes_per_row']:.1f}")
            lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--data-seed", type=int, default=20261130)
    t.add_argument("--train-games", type=int, default=None)
    t.add_argument("--minutes", type=float, default=30.0)
    t.add_argument("--max-steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--eval-every", type=int, default=500)
    r = sub.add_parser("report")
    r.add_argument("--draws", type=int, default=1000)
    r.add_argument("--boot-seed", type=int, default=20261130)
    for q in (t, r):
        q.add_argument("--data", type=Path, required=True)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--m1c", type=Path, default=None)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log = Logger(args.out / (f"train-s{args.seed}.log" if args.cmd == "train" else "report.log"))
    if args.cmd == "train":
        stage_train(args.data, args.out, m1c=args.m1c, seed=args.seed, data_seed=args.data_seed,
                    train_games=args.train_games, minutes=args.minutes, max_steps=args.max_steps, batch=args.batch,
                    lr=args.lr, eval_every=args.eval_every, log=log)
    else:
        if args.m1c is None:
            raise SystemExit("report needs --m1c")
        stage_report(args.data, args.out, m1c=args.m1c, draws=args.draws, seed=args.boot_seed, log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
