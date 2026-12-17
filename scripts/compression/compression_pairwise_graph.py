#!/usr/bin/env python3
"""State-compression milestone G3: the graph value model fine-tuned on afterstate pairs.

G2 found that the G1 graph model (trained on turn-start win labels) separates every option at a
decision but does not rank them better than Builder. G3 fine-tunes it on the options of the SAME
position, labelled by their paired continuations, and evaluates on the eval decision bank.

Data. Each training-bank position is re-derived exactly as G2 does (``compression_decisions_graph
.afterstate_views``: same envs, same determinization seeds for buy_development, checked against the
stored arrays), in both arms (``as_is`` = view right after the action; ``projected`` = after the mover
then ends its turn). Only OFFERED candidates are used. A candidate's score is the weighted mean of
its afterstate rows' win probabilities (buy_development: its stored draws), as in G2; training uses
the logit of that mean, so training and evaluation rank candidates identically.

Loss (one choice, no turn-start term). Bradley-Terry on discordant paired continuations: for options
a, b of a position, ``N[a, b]`` = continuations j where a won and b did not. The bank's continuations
use common random numbers (same determinization, dice and Builder seeds for every option), so
concordant continuations (both won / both lost) carry no information about the ranking and are
dropped, and the discordant ones are exactly the paired evidence:
``loss = -sum_{a != b} N[a, b] / n * log sigmoid(s_a - s_b)`` per position, averaged over positions.
Its optimum is ``sigmoid(s_a - s_b) = N[a, b] / (N[a, b] + N[b, a])`` (McNemar's paired odds). No
turn-start log-loss regulariser: it would need the 5 GB-class G1 corpus in memory and its labels are
the ones that did not rank; instead the model starts from the G1 weights and early-stops on a
held-out slice of training-bank positions, split by game (board), whose initial loss is the bar.

Baseline. A linear score on the Builder-56 afterstate features (standardised as M2b's ``logit_56``
and initialised from its coefficients) trained with the same loss, split and early stopping: it
separates "the graph helps" from "pairwise training helps".

Evaluation on the eval bank, same metric and pick rules as G2: Δwin of the argmax pick vs Builder's
own pick (first index on ties; tie-averaged within --tol for probability scores), with a 95%
bootstrap CI over BOARDS (positions come two per game) and over positions; paired against
``pls_d2_56`` (M2b), the G2 graph model (the unchanged G1 models) and each other. Training and eval
banks must not share a board seed (refused).

    python scripts/compression_pairwise_graph.py --train-bank ../bank/base-train-p300-n16 \\
        --eval-bank ../bank/base-p100-n64 --m2b ../m2b-full --g2 ../g2 --out ../g3
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_decisions as cd  # noqa: E402
import compression_decisions_graph as cdg  # noqa: E402
import compression_graph as cg  # noqa: E402
from catan_engine import decision_bank as db  # noqa: E402
from catan_engine import state_graph as sg  # noqa: E402

ARMS = cd.ARMS
TOL = cdg.TOL
PROB_KEYS = ("g3_graph", "g2_graph", "pls_d2_56")  # probability scores: tie tolerance --tol; others 1e-9


# ====================================================================== targets, loss, split (pure)

def discordant_counts(won: np.ndarray) -> np.ndarray:
    """``N[a, b]`` = continuations j in which option a won and option b did not (paired: same j)."""
    w = np.asarray(won) > 0
    return (w[:, None, :] & ~w[None, :, :]).sum(-1).astype(np.float64)


def position_target(position: dict) -> dict:
    """Offered candidates (bank indices) and their discordant counts per continuation."""
    offered = np.flatnonzero(position["meta"]["choice"])
    won = position["arrays"]["won"][offered]
    return {"candidates": offered, "counts": discordant_counts(won) / won.shape[1]}


def bt_loss_np(scores: np.ndarray, counts: np.ndarray) -> float:
    """Bradley-Terry negative log likelihood of the discordant outcomes (numpy reference)."""
    d = np.asarray(scores, np.float64)[:, None] - np.asarray(scores, np.float64)[None, :]
    return float(-(counts * -np.logaddexp(0.0, -d)).sum())


def bt_loss(torch, scores, counts):
    d = scores[:, None] - scores[None, :]
    return -(counts * torch.nn.functional.logsigmoid(d)).sum()


def aggregate(torch, row_scores, cand, weight, n: int, kind: str):
    """Candidate scores from row scores: ``prob`` = logit of the weighted mean win probability;
    ``linear`` = weighted mean score."""
    if kind == "prob":
        p = row_scores.new_zeros(n).index_add(0, cand, weight * torch.sigmoid(row_scores))
        p = p.clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)
    return row_scores.new_zeros(n).index_add(0, cand, weight * row_scores)


def check_disjoint(train_boards, eval_boards) -> None:
    shared = sorted(set(int(b) for b in train_boards) & set(int(b) for b in eval_boards))
    if shared:
        raise SystemExit(f"training and eval banks share {len(shared)} board seed(s), e.g. {shared[:5]}; "
                         "build the training bank with another --board-seed-base")


def split_by_board(boards, val_frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Position indices (train, val); every board (game) lies wholly on one side."""
    boards = np.asarray(boards)
    unique = np.unique(boards)
    n_val = int(round(val_frac * len(unique))) if len(unique) > 1 else 0
    n_val = min(max(n_val, 1 if val_frac > 0 and len(unique) > 1 else 0), len(unique) - 1)
    val_boards = set(np.random.default_rng(seed).permutation(unique)[:n_val].tolist())
    is_val = np.asarray([b in val_boards for b in boards.tolist()])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def board_ci(values: np.ndarray, boards, rounds: int, seed: int = 0) -> list[float] | None:
    """95% cluster bootstrap CI of the mean over positions, resampling boards."""
    values = np.asarray(values, np.float64)
    _, inv = np.unique(np.asarray(boards), return_inverse=True)
    G = inv.max() + 1 if len(inv) else 0
    if G < 2:
        return None
    sums, counts = np.bincount(inv, weights=values, minlength=G), np.bincount(inv, minlength=G)
    idx = np.random.default_rng(seed).integers(0, G, size=(rounds, G))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


# ====================================================================== bank -> model inputs

class Prepared:
    """One bank's offered-candidate afterstates in both arms: graph tables, Builder-56 rows, targets.

    Rows are contiguous per position (``start[i]:start[i+1]``); ``cand`` indexes the position's
    offered candidates (``targets[i]['candidates']``)."""

    def __init__(self, directory: Path, max_positions: int | None, log):
        bank, info = cd.load_bank(directory)
        if max_positions:
            bank = bank[:max_positions]
        if not bank:
            raise SystemExit(f"{directory}: no finished positions")
        self.directory, self.complete = str(directory), info["complete"] and max_positions is None
        self.bank = bank
        self.boards = np.asarray([p["meta"]["board_seed"] for p in bank])
        self.targets = [position_target(p) for p in bank]
        tables: dict[str, list] = {a: [] for a in ARMS}
        b56: dict[str, list] = {a: [] for a in ARMS}
        cand, weight, start, rows = [], [], [0], []
        projection = Counter()
        topology = None
        t0 = time.time()
        for p, target in zip(bank, self.targets):
            entries, counts = cdg.afterstate_views(p, info["replays"][p["meta"]["game_index"]])
            projection.update(counts)
            local = {int(c): i for i, c in enumerate(target["candidates"])}
            if sorted({e["candidate"] for e in entries}) != sorted(local):
                raise AssertionError(f"{p['meta']['position_id']}: afterstates do not cover the offered candidates")
            topology = topology or sg.Topology.from_view(entries[0]["as_is"])
            for arm in ARMS:
                tables[arm].append(sg.GraphTable.from_graphs([sg.encode_graph(e[arm], topology) for e in entries]))
            b56["as_is"].append(p["arrays"]["after_b56"][[e["row"] for e in entries]])
            b56["projected"].append(np.stack([e["projected_b56"] for e in entries]))
            cand += [local[e["candidate"]] for e in entries]
            weight += [float(p["arrays"]["after_weight"][e["row"]]) for e in entries]
            rows += [e["row"] for e in entries]
            start.append(start[-1] + len(entries))
        self.topology = topology
        self.tables = {a: sg.GraphTable.concat(tables[a]) for a in ARMS}
        self.b56 = {a: np.concatenate(b56[a]).astype(np.float64) for a in ARMS}
        self.cand, self.weight = np.asarray(cand, np.int64), np.asarray(weight, np.float32)
        self.bank_row = np.asarray(rows, np.int64)
        self.start = np.asarray(start, np.int64)
        self.projection = dict(projection)
        log(f"{directory}: {len(bank)} positions, {len(cand)} offered afterstate rows, projection "
            f"{self.projection}, prepared in {time.time() - t0:.0f}s")

    def rows_of(self, positions) -> np.ndarray:
        return np.concatenate([np.arange(self.start[i], self.start[i + 1]) for i in positions])

    def full_scores(self, i: int, cand_scores: np.ndarray) -> np.ndarray:
        """Per bank candidate (extras -inf) from per offered-candidate scores."""
        p = self.bank[i]
        s = np.full(len(p["meta"]["candidates"]), -np.inf)
        s[self.targets[i]["candidates"]] = cand_scores
        return s


# ====================================================================== scorers

class GraphScorer:
    kind = "prob"

    def __init__(self, torch, model, arm: str):
        self.torch, self.model, self.arm = torch, model, arm

    def rows(self, data: Prepared, rows: np.ndarray):
        return self.model(data.tables[self.arm].assemble(rows))[0]

    def parameters(self):
        return self.model.parameters()

    def state(self):
        return copy.deepcopy(self.model.state_dict())

    def load(self, state):
        self.model.load_state_dict(state)


class LinearScorer:
    """s = beta . z, z = Builder-56 standardised as M2b's logit_56; beta initialised from logit_56."""
    kind = "linear"

    def __init__(self, torch, spec: dict, arm: str):
        self.torch, self.arm = torch, arm
        self.idx = np.asarray(spec["index"], np.int64)
        self.mean, self.std = np.asarray(spec["mean"]), np.asarray(spec["std"])
        self.beta = torch.nn.Parameter(torch.tensor(np.asarray(spec["beta"][1:]), dtype=torch.float64))

    def rows(self, data: Prepared, rows: np.ndarray):
        z = (data.b56[self.arm][rows][:, self.idx] - self.mean) / self.std
        return self.torch.from_numpy(z) @ self.beta

    def parameters(self):
        return [self.beta]

    def state(self):
        return self.beta.detach().clone()

    def load(self, state):
        with self.torch.no_grad():
            self.beta.copy_(state)


def position_scores(torch, scorer, data: Prepared, positions, *, chunk: int = 512) -> list:
    """Per position: candidate scores (offered candidates, as torch tensors) in one or more forwards."""
    out = []
    positions = list(positions)
    i = 0
    while i < len(positions):
        group = [positions[i]]
        n = data.start[positions[i] + 1] - data.start[positions[i]]
        i += 1
        while i < len(positions) and n + data.start[positions[i] + 1] - data.start[positions[i]] <= chunk:
            n += data.start[positions[i] + 1] - data.start[positions[i]]
            group.append(positions[i])
            i += 1
        rows = data.rows_of(group)
        r = scorer.rows(data, rows)
        offset = 0
        for p in group:
            k = int(data.start[p + 1] - data.start[p])
            seg = slice(offset, offset + k)
            cand = torch.from_numpy(data.cand[rows[seg]])
            w = torch.from_numpy(data.weight[rows[seg]]).to(r.dtype)
            out.append(aggregate(torch, r[seg], cand, w, len(data.targets[p]["candidates"]), scorer.kind))
            offset += k
    return out


def mean_loss(torch, scorer, data: Prepared, positions) -> float:
    with torch.no_grad():
        scores = position_scores(torch, scorer, data, positions)
        return float(np.mean([float(bt_loss(torch, s, torch.from_numpy(data.targets[p]["counts"]).to(s.dtype)))
                              for s, p in zip(scores, positions)]))


def pick_value(torch, scorer, data: Prepared, positions) -> float:
    """Mean paired Δwin of the argmax pick vs Builder over ``positions`` (descriptive, for logs)."""
    with torch.no_grad():
        scores = position_scores(torch, scorer, data, positions)
    diffs = []
    for s, p in zip(scores, positions):
        v = db.candidate_values(data.bank[p])
        c = int(data.targets[p]["candidates"][int(np.argmax(s.numpy()))])
        diffs.append(v[c] - v[data.bank[p]["meta"]["builder_index"]])
    return float(np.mean(diffs))


def finetune(torch, scorer, data: Prepared, train_idx, val_idx, *, epochs: int, lr: float, batch: int,
             patience: int, seed: int, weight_decay: float, log, label: str) -> dict:
    """AdamW on the Bradley-Terry loss over batches of positions; keeps the best val-loss state (init counts)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=weight_decay)
    best = {"epoch": 0, "val_loss": mean_loss(torch, scorer, data, val_idx), "state": scorer.state()}
    curve = [{"epoch": 0, "train_loss": mean_loss(torch, scorer, data, train_idx), "val_loss": best["val_loss"],
              "val_dwin": pick_value(torch, scorer, data, val_idx)}]
    log(f"  {label} epoch 0: train {curve[0]['train_loss']:.4f} val {best['val_loss']:.4f} "
        f"val Δwin {curve[0]['val_dwin']:+.4f}")
    t0, stale = time.time(), 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(train_idx)
        losses = []
        for b in range(0, len(order), batch):
            group = order[b:b + batch].tolist()
            scores = position_scores(torch, scorer, data, group)
            loss = sum(bt_loss(torch, s, torch.from_numpy(data.targets[p]["counts"]).to(s.dtype))
                       for s, p in zip(scores, group)) / len(group)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        val = mean_loss(torch, scorer, data, val_idx)
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val,
                      "val_dwin": pick_value(torch, scorer, data, val_idx)})
        log(f"  {label} epoch {epoch}: train {curve[-1]['train_loss']:.4f} val {val:.4f} "
            f"val Δwin {curve[-1]['val_dwin']:+.4f} ({time.time() - t0:.0f}s)")
        if val < best["val_loss"] - 1e-6:
            best, stale = {"epoch": epoch, "val_loss": val, "state": scorer.state()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    scorer.load(best["state"])
    return {"best_epoch": best["epoch"], "init_val_loss": curve[0]["val_loss"], "best_val_loss": best["val_loss"],
            "init_val_dwin": curve[0]["val_dwin"], "best_val_dwin": curve[best["epoch"]]["val_dwin"],
            "epochs_run": len(curve) - 1, "seconds": time.time() - t0, "curve": curve}


# ====================================================================== evaluation

def eval_scores(torch, data: Prepared, scorers: list, *, average: str) -> list[np.ndarray]:
    """Per eval position, per bank candidate: ``prob`` = mean over scorers of the weighted mean win
    probability (G2's rule); ``linear`` = the (single) linear score. Extras -inf."""
    positions = list(range(len(data.bank)))
    total = None
    for scorer in scorers:
        with torch.no_grad():
            s = position_scores(torch, scorer, data, positions)
        vals = [torch.sigmoid(x).double().numpy() if average == "prob" else x.double().numpy() for x in s]
        total = vals if total is None else [a + b for a, b in zip(total, vals)]
    return [data.full_scores(i, v / len(scorers)) for i, v in enumerate(total)]


def frozen_linear_scores(data: Prepared, model: cd.LinearModel, arm: str) -> list[np.ndarray]:
    """An M2b linear model (probability) as M2b scores it: weighted mean over the candidate's rows."""
    p = model.predict({model.source: data.b56[arm]}) if model.source == "b56" else None
    if p is None:
        raise ValueError("only Builder-56 linear models are supported")
    out = []
    for i in range(len(data.bank)):
        seg = slice(data.start[i], data.start[i + 1])
        s = np.zeros(len(data.targets[i]["candidates"]))
        np.add.at(s, data.cand[seg], data.weight[seg].astype(np.float64) * p[seg])
        out.append(data.full_scores(i, s))
    return out


def evaluate(data: Prepared, scores: dict[str, list[np.ndarray]], pairs: list[tuple[str, str]], *,
             tol: float, rounds: int) -> dict:
    bank, boards = data.bank, data.boards
    values = [db.candidate_values(p) for p in bank]
    builder = [p["meta"]["builder_index"] for p in bank]
    bval = np.asarray([v[b] for v, b in zip(values, builder)])
    picks = {"builder": builder}
    tie_win, first_win, extra = {}, {}, {}
    for key, s in scores.items():
        t = tol if key.split("|")[0] in PROB_KEYS else 1e-9
        chosen = [int(np.argmax(x)) for x in s]
        picks[key] = chosen
        win, margin = cdg.tie_values(bank, s, t)
        tie_win[key] = win
        first_win[key] = np.asarray([v[c] for v, c in zip(values, chosen)])
        extra[key] = {"board_ci95": board_ci(first_win[key] - bval, boards, rounds),
                      "tie_avg_win_diff": float((win - bval).mean()),
                      "tie_avg_board_ci95": board_ci(win - bval, boards, rounds),
                      "tie_tolerance": t, "ties": sum(int(len(cdg.tied_set(x, t)) > 1) for x in s),
                      "end_turn_rate": float(np.mean([cd.candidate_type(p, c) == "end_turn"
                                                      for p, c in zip(bank, chosen)])),
                      "by_type": cd.by_type(bank, chosen),
                      "roads": cdg.road_behaviour(bank, s, chosen, t)}
    report = db.evaluate_picks(bank, picks, rounds=rounds, seed=0)
    for key, value in extra.items():
        report[key].update(value)
    report["builder"]["end_turn_rate"] = float(np.mean([cd.candidate_type(p, b) == "end_turn"
                                                        for p, b in zip(bank, builder)]))
    paired = {}
    for a, b in pairs:
        if a not in scores or b not in scores:
            continue
        d, dt = first_win[a] - first_win[b], tie_win[a] - tie_win[b]
        paired[f"{a} - {b}"] = {"diff": float(d.mean()), "board_ci95": board_ci(d, boards, rounds),
                                "position_ci95": db._bootstrap_ci(d, rounds, 0),
                                "tie_avg_diff": float(dt.mean()), "tie_avg_board_ci95": board_ci(dt, boards, rounds),
                                "agree": float(np.mean([i == j for i, j in zip(picks[a], picks[b])]))}
    return {"results": report, "paired": paired, "random_expected": cd.random_expected(bank),
            "picks": picks, "boards": len(np.unique(boards))}


def reproduction(g2_dir: Path | None, data: Prepared, results: dict) -> dict:
    """G2 graph / pls_d2_56 rows vs G2's report.json for the same bank (complete banks only)."""
    if g2_dir is None or not (g2_dir / "report.json").exists() or not data.complete:
        return {}
    ref = {b["label"]: b["result"]["results"] for b in json.loads((g2_dir / "report.json").read_text())["banks"]}
    name = Path(data.directory).name
    if name not in ref:
        return {}
    out = {}
    for arm in ARMS:
        for ours, theirs in ((f"g2_graph|{arm}", f"graph|{arm}"), (f"pls_d2_56|{arm}", f"pls_d2_56|{arm}")):
            if ours in results and theirs in ref[name]:
                a, b = results[ours]["win_diff_vs_builder"], ref[name][theirs]["win_diff_vs_builder"]
                out[ours] = {"ours": a, "g2": b, "match": abs(a - b) < 1e-9}
    return out


# ====================================================================== report

def _ci(x, ci):
    if x is None:
        return "—"
    return f"{x:+.3f}" if ci is None else f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _md(key: str) -> str:
    """A model key for a markdown table cell (``|`` would split the cell)."""
    return key.replace("|", " / ")


DESCRIPTIONS = {
    "g3_graph": "graph, fine-tuned on pairs (G3; seeds averaged)",
    "g3_lin56": "linear Builder-56, trained on pairs (G3 baseline)",
    "g2_graph": "graph, turn-start G1 models (G2)",
    "pls_d2_56": "PLS d=2 on Builder-56 (M2b)",
}


def write_report(out: Path, r: dict) -> None:
    ev, tr = r["eval"], r["training"]
    res = ev["results"]
    lines = ["# State compression G3: graph value model trained on afterstate pairs (base)", "",
             "**Development data, exploratory.** " + ("" if r["eval_bank"]["complete"] and r["train_bank"]["complete"]
                                                      else "**SMOKE / PARTIAL banks — numbers are meaningless.** "),
             f"Training bank `{r['train_bank']['directory']}` ({r['train_bank']['positions']} positions, "
             f"{r['train_bank']['boards']} boards; train/val {r['split']['train_positions']}/"
             f"{r['split']['val_positions']} positions, split by board). Eval bank `{r['eval_bank']['directory']}` "
             f"({r['eval_bank']['positions']} positions, {ev['boards']} boards). No board seed is shared (checked).", "",
             "- Loss: Bradley-Terry on discordant paired continuations (common random numbers), within position; "
             "no turn-start term; start from the G1 weights (graph) / M2b logit_56 (linear); early stop on the "
             "held-out positions' loss (epoch 0 = the initial model is eligible).",
             "- Score = weighted mean win probability over a candidate's afterstate rows (G2's rule); the graph "
             "ensemble averages probabilities over seeds. Picks: argmax, first index on ties; tie-averaged Δwin "
             f"breaks ties within {r['tol']:g} (probability scores) / 1e-9 (linear) uniformly in expectation.",
             f"- CIs: 95% bootstrap over boards (cluster) and over positions, {r['rounds']} resamples.", "",
             "## Training", "",
             cb._table([[_md(k), v["best_epoch"], v["epochs_run"], f"{v['init_val_loss']:.4f}", f"{v['best_val_loss']:.4f}",
                         f"{v['init_val_dwin']:+.3f}", f"{v['best_val_dwin']:+.3f}", f"{v['seconds']:.0f}"]
                        for k, v in tr.items()],
                       ["model", "best epoch", "epochs run", "val loss (init)", "val loss (best)",
                        "val Δwin (init)", "val Δwin (best)", "seconds"]), "",
             "## Eval: Δwin vs Builder's pick", ""]
    rows = []
    for key in ["builder"] + [k for k in res if k != "builder"]:
        x = res[key]
        name, _, arm = key.partition("|")
        rows.append([DESCRIPTIONS.get(name, name), arm or "—", _ci(x["win_diff_vs_builder"], x.get("board_ci95")),
                     _ci(x["win_diff_vs_builder"], x["ci95"]),
                     _ci(x.get("tie_avg_win_diff"), x.get("tie_avg_board_ci95")) if "tie_avg_win_diff" in x else "—",
                     cd._f(x["margin_diff_vs_builder"], 2), cd._f(x["oracle_regret"], 3, False),
                     cd._f(x["agree_builder"], 2, False), cd._f(x.get("end_turn_rate"), 2, False), x.get("ties", 0)])
    rnd = ev["random_expected"]
    rows.append(["random (expected)", "—", cd._f(rnd["win_diff_vs_builder"]), "—", "—",
                 cd._f(rnd["margin_diff_vs_builder"], 2), "—", "—", "—", "—"])
    lines += [cb._table(rows, ["model", "arm", "Δwin [board CI]", "Δwin [position CI]", "tie-avg Δwin [board CI]",
                               "Δmargin", "oracle regret", "agree Builder", "end_turn picks", "ties"]), "",
              "## Paired (same positions; per-position value difference of the picks)", "",
              cb._table([[_md(k), _ci(v["diff"], v["board_ci95"]), _ci(v["diff"], v["position_ci95"]),
                          _ci(v["tie_avg_diff"], v["tie_avg_board_ci95"]), cd._f(v["agree"], 2, False)]
                         for k, v in ev["paired"].items()],
                        ["pair", "Δwin [board CI]", "Δwin [position CI]", "tie-avg [board CI]", "same pick"]), "",
              "## Picks by type (n: mean Δwin vs Builder / mean oracle regret) and roads", ""]
    trows = []
    for key in [k for k in res if k != "builder"]:
        bt, rb = res[key]["by_type"], res[key]["roads"]
        trows.append([_md(key)] + [f"{bt[t]['n']}: {bt[t]['win_diff']:+.3f} / {bt[t]['regret']:.3f}" if t in bt else "—"
                              for t in cd.TYPES]
                     + [f"{rb['same_road_as_builder']}/{rb['both_picked_road']}", rb["several_roads_tied_at_max"]])
    lines += [cb._table(trows, ["model|arm"] + list(cd.TYPES) + ["same road as Builder / both road",
                                                                 "≥2 roads tied at max"]), "",
              "## Checks", "",
              f"- Board seeds: train {r['train_bank']['board_range']}, eval {r['eval_bank']['board_range']}; shared: 0.",
              f"- Afterstates re-derived from the replays and matched to the stored arrays for every offered row "
              f"(train {r['train_bank']['rows']} rows, eval {r['eval_bank']['rows']} rows); projection "
              f"train {r['train_bank']['projection']}, eval {r['eval_bank']['projection']}.",
              "- G2 reproduction (first-index Δwin vs `g2/report.json`): "
              + (", ".join(f"{k} {'ok' if v['match'] else 'MISMATCH ' + str(v)}" for k, v in r["reproduction"].items())
                 or "not applicable (partial bank or no reference)") + ".", "",
              "## Caveats", "",
              "- Labels are Builder continuations; Δwin vs Builder's own pick favours Builder-like choices.",
              "- Training labels are 16 continuations per option (eval: 64); options' values are noisy and the "
              "eval oracle is biased upward.",
              "- The eval bank was examined in M2b/G2 (development data); nothing here is confirmatory.",
              f"- Peak RSS: {r['peak_rss_mb']:.0f} MB.", "", "## Rerun", "", "```", r["command"], "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train-bank", type=Path, required=True)
    parser.add_argument("--eval-bank", type=Path, required=True)
    parser.add_argument("--m2b", type=Path, required=True, help="M2b output (models/linear.json: pls_d2_56, logit_56)")
    parser.add_argument("--graph-models", type=Path, default=cg.DEFAULT_MODELS, help="directory of G1 graph-s*.pt")
    parser.add_argument("--g2", type=Path, default=None, help="G2 output, for the reproduction check")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8, help="positions per step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lin-lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-train-positions", type=int, default=None, help="smoke tests only")
    parser.add_argument("--max-eval-positions", type=int, default=None, help="smoke tests only")
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    arms = [a for a in args.arms.split(",") if a]
    if not arms or any(a not in ARMS for a in arms):
        parser.error(f"--arms must be a subset of {ARMS}")
    if args.train_bank.resolve() == args.eval_bank.resolve():
        raise SystemExit("training and eval banks are the same directory")
    args.out.mkdir(parents=True, exist_ok=True)
    log = cd.Logger(args.out / "run.log")
    command = "python scripts/compression_pairwise_graph.py " + " ".join(argv if argv is not None else sys.argv[1:])
    torch = cg._torch(3)
    torch.manual_seed(args.seed)

    # Refuse shared boards before any expensive work (positions' metas only).
    def board_seeds(directory: Path, limit):
        bank, _ = cd.load_bank(directory)
        return [p["meta"]["board_seed"] for p in (bank[:limit] if limit else bank)]
    check_disjoint(board_seeds(args.train_bank, args.max_train_positions),
                   board_seeds(args.eval_bank, args.max_eval_positions))

    train = Prepared(args.train_bank, args.max_train_positions, log)
    evalb = Prepared(args.eval_bank, args.max_eval_positions, log)
    check_disjoint(train.boards, evalb.boards)
    train_idx, val_idx = split_by_board(train.boards, args.val_frac, args.seed)
    if len(val_idx) == 0 or len(train_idx) == 0:
        raise SystemExit("need at least two boards in the training bank for a train/val split")
    assert not set(train.boards[train_idx]) & set(train.boards[val_idx])

    paths = sorted(Path(args.graph_models).glob("graph-s*.pt"))
    if not paths:
        raise SystemExit(f"no graph-s*.pt in {args.graph_models}")
    linear = json.loads((args.m2b / "models" / "linear.json").read_text())
    pls = cd.LinearModel(linear["pls_d2_56"])
    training, scores = {}, {}
    (args.out / "models").mkdir(exist_ok=True)
    for arm in arms:
        g2_scorers, g3_scorers = [], []
        for path in paths:
            model, topology = cg.load_model(torch, path)
            if topology.signature() != train.topology.signature() or topology.signature() != evalb.topology.signature():
                raise SystemExit(f"{path}: the banks' board topology differs from the model's")
            g2_scorers.append(GraphScorer(torch, model, arm))
            tuned = GraphScorer(torch, copy.deepcopy(model), arm)
            seed = int(path.stem.split("-s")[-1])
            torch.manual_seed(args.seed + seed)
            label = f"g3_graph|{arm}|s{seed}"
            log(f"fine-tuning {label} from {path.name}")
            training[label] = finetune(torch, tuned, train, train_idx, val_idx, epochs=args.epochs, lr=args.lr,
                                       batch=args.batch, patience=args.patience, seed=args.seed + seed,
                                       weight_decay=args.weight_decay, log=log, label=label)
            blob = torch.load(path, weights_only=False)
            cg.save_model(args.out / "models" / f"g3-graph-{arm}-s{seed}.pt", tuned.model, topology, blob["config"],
                          {"init": str(path), "arm": arm, "fit": {k: v for k, v in training[label].items()
                                                                  if k != "curve"}})
            g3_scorers.append(tuned)
        lin = LinearScorer(torch, linear["logit_56"], arm)
        label = f"g3_lin56|{arm}"
        log(f"training {label} from M2b logit_56")
        training[label] = finetune(torch, lin, train, train_idx, val_idx, epochs=args.epochs, lr=args.lin_lr,
                                   batch=args.batch, patience=args.patience, seed=args.seed,
                                   weight_decay=args.weight_decay, log=log, label=label)
        scores[f"g3_graph|{arm}"] = eval_scores(torch, evalb, g3_scorers, average="prob")
        scores[f"g3_lin56|{arm}"] = eval_scores(torch, evalb, [lin], average="linear")
        scores[f"g2_graph|{arm}"] = eval_scores(torch, evalb, g2_scorers, average="prob")
        scores[f"pls_d2_56|{arm}"] = frozen_linear_scores(evalb, pls, arm)
    pairs = []
    for arm in arms:
        g3, lin = f"g3_graph|{arm}", f"g3_lin56|{arm}"
        pairs += [(g3, f"pls_d2_56|{arm}"), (g3, f"g2_graph|{arm}"), (g3, lin), (lin, f"pls_d2_56|{arm}")]
    ev = evaluate(evalb, scores, pairs, tol=args.tol, rounds=args.rounds)
    ev["scores"] = {k: [[float(y) if np.isfinite(y) else None for y in x] for x in v] for k, v in scores.items()}
    for key in (k for k in ev["results"] if k != "builder"):
        x = ev["results"][key]
        log(f"  {key}: Δwin {x['win_diff_vs_builder']:+.4f} board CI {x['board_ci95']} "
            f"tie-avg {x['tie_avg_win_diff']:+.4f} ties {x['ties']}")
    for key, v in ev["paired"].items():
        log(f"  {key}: {v['diff']:+.4f} board CI {v['board_ci95']}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def bank_info(d: Prepared) -> dict:
        return {"directory": d.directory, "complete": d.complete, "positions": len(d.bank),
                "boards": int(len(np.unique(d.boards))), "rows": int(len(d.cand)), "projection": d.projection,
                "board_range": [int(d.boards.min()), int(d.boards.max())],
                "continuations": sorted({p["meta"]["continuations"] for p in d.bank})}
    report = {"command": command, "tol": args.tol, "rounds": args.rounds, "arms": arms, "peak_rss_mb": rss_mb,
              "train_bank": bank_info(train), "eval_bank": bank_info(evalb),
              "split": {"val_frac": args.val_frac, "train_positions": int(len(train_idx)),
                        "val_positions": int(len(val_idx)),
                        "val_boards": sorted(int(b) for b in set(train.boards[val_idx]))},
              "hyper": {k: getattr(args, k) for k in ("epochs", "patience", "batch", "lr", "lin_lr", "weight_decay",
                                                      "seed", "val_frac")},
              "graph_models": [str(p) for p in paths], "training": training, "eval": ev,
              "reproduction": reproduction(args.g2, evalb, ev["results"])}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False,
                                                     default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    write_report(args.out, report)
    log(f"wrote {args.out / 'REPORT.md'} (peak RSS {rss_mb:.0f} MB); reproduction {report['reproduction']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
