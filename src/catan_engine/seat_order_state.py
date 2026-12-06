"""Seat-order study, part 2: compressed end-of-setup state, measurement / power, map dependence. Plays no games.

    python -m catan_engine.seat_order_state extract GAMES-CACHE --root REPO --output DIR [--workers 2]
    python -m catan_engine.seat_order_state analyze DIR [--draws 100]

``extract`` replays the stored games of the study's homogeneous cells (``seat_order`` games cache) through
setup only and keeps, per game, the pick positions, the winner and the box-score hand features, and

- for the mediation cells (``MEDIATION_CELLS``): each seat's end-of-setup state from its own view at the
  first turn start (round 0) in the compression module's encoding (``state_tokens.encode_view``; Builder-56
  for Base), split into the seat's **own** fields and its opponents' fields;
- for every cell: the board-only features of ``measure.board`` (pre-treatment) and ``spot_dominance``.

Position leakage. At round 0 the flat state names the current player (``player.r*.current``,
``global.current_r*``), which *is* the pick position (the first picker rolls first); opponents are stored by
relative seat (``player.r1`` = the next seat), so for the last picker ``r1`` is the first picker. Mediation
uses only order-free inputs: the seat's own fields minus the current-player flag, plus (one variant)
opponents' fields averaged and maximised over opponents. Builder-56 drops ``own_turn``.

``analyze`` writes ``analysis.json`` with: (1) KHB mediation (``seat_order.mediation``) per cell and state
set, with the absorbed share decomposed by state component; (2) cross-fitted board-covariate variance
reduction of position contrasts and games needed; (3) position x map-axis interactions in the conditional
logit (exploratory).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

from . import seat_order as so

MEDIATION_CELLS = (
    "Base | base (random) | 3 | builder",
    "Base | base (random) | 4 | room_base_builder",
    "Base | base (random) | 4 | learned_base_builder",
    "C&K | base (random) | 4 | explore_ck_builder",
    "Seafarers | new-shores (random) | 4 | learned_seafarers_builder_random",
    "Seafarers | four-islands (random) | 4 | learned_seafarers_builder_random",
)
# Board features only (variance reduction, power, map axes); the mediation cells are included as well.
BOARD_CELLS = (
    "Base | base (random) | 4 | builder",
    "Base | base (random) | 4 | port_route_tuned",
    "Base | base (random) | 4 | trader_factory",
    "Base | base (random) | 4 | explore_base_builder",
    "Base | base (random) | 4 | explore_base_mcts",
    "C&K | base (random) | 4 | room_ck_builder",
    "C&K | base (random) | 4 | learned_ck_builder",
    "Seafarers | new-shores (random) | 4 | room_seafarers_builder",
    "Seafarers | new-shores (random) | 4 | explore_seafarers_builder",
    "Seafarers | four-islands (random) | 4 | room_seafarers_builder",
    "Seafarers | new-shores (fixed) | 4 | explore_seafarers_builder",
)
EXTRACT_VERSION = 1


# ---------------------------------------------------------------------------
# Field selection: own / opponent, order-free


def is_own(name: str) -> bool:
    """The seat's own fields of the flat state, minus anything that names the current player."""
    slot, field = name.rsplit(".", 1)
    head = slot.split(".")[0]
    if head in ("bld", "knt"):
        return slot.split(".")[1] == "r0"
    if slot == "player.r0":
        return field != "current" and not field.startswith("rel_")
    if head == "hand":
        return True
    if head == "hex":   # per-hex own presence (board-only hex fields are constant within a game)
        return field.endswith("_r0") and not field.startswith("merchant")
    return False


def opponent_slot(name: str) -> tuple[int, str] | None:
    """(relative seat k >= 1, seat-free field key) for an opponent field, else None."""
    slot, field = name.rsplit(".", 1)
    parts = slot.split(".")
    if parts[0] == "player" and parts[1] != "r0":
        if field == "current" or field.startswith("rel_"):
            return None
        return int(parts[1][1:]), f"player.{field}"
    if parts[0] in ("bld", "knt") and parts[1] != "r0":
        if field.startswith("owner_"):
            return None
        return int(parts[1][1:]), f"{parts[0]}.all.{field}"   # pooled over the opponent's building slots
    return None


def split_state(names: Sequence[str], flat: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """(own fields, opponent aggregates) of one seat's flat state; zeros left out (sparse)."""
    own = {n: float(v) for n, v in zip(names, flat) if v and is_own(n)}
    per_opp: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    opps = set()
    for n, v in zip(names, flat):
        key = opponent_slot(n)
        if key is None:
            continue
        opps.add(key[0])
        if v:
            per_opp[key[0]][key[1]] += float(v)
    fields = {f for d in per_opp.values() for f in d}
    agg: dict[str, float] = {}
    for f in fields:
        vals = [per_opp[k].get(f, 0.0) for k in sorted(opps)]
        agg[f"opp_mean.{f}"] = float(np.mean(vals))
        agg[f"opp_max.{f}"] = float(np.max(vals))
    return own, agg


def spot_dominance(game, players: int) -> float:
    """Pre-registered spot-inequality index of a fresh board: mean pips of the best ``players`` spots minus
    the mean of the next ``2 * players`` (a few dominant spots -> large)."""
    from .measure.board import TERRAIN_OF, pips
    vertex: dict[str, float] = {}
    for h in game.board.hexes.values():
        terrain = h.terrain.name.lower()
        if terrain in TERRAIN_OF or terrain == "gold":
            for v in h.vertices:
                vertex[v] = vertex.get(v, 0.0) + pips(h.number)
    spots = np.sort(np.array(list(vertex.values())))[::-1]
    return float(spots[:players].mean() - spots[players:3 * players].mean())


# ---------------------------------------------------------------------------
# Extraction


def setup_state(directory: str, game: dict[str, Any], *, with_state: bool) -> dict[str, Any]:
    """Board features of the game's board and (``with_state``) every seat's end-of-setup state."""
    from .compression.extract import _env_for
    from .measure.board import features_of_game
    with gzip.open(Path(directory) / game["replay_file"], "rt") as handle:
        record = json.load(handle)
    if record["seed"] != game["seed"]:
        raise ValueError("replay seed does not match the game row")
    env = _env_for(record)
    n = record["players"]
    out: dict[str, Any] = {"board": features_of_game(env.game), "spot_dominance": spot_dominance(env.game, n)}
    if not with_state:
        return out
    from . import state_tokens as st
    for d in record["decisions"]:
        if env.game.phase == "roll":
            break
        env.step(d["player"], d["action"])
    if env.game.phase != "roll" or env.game.turn != 0:
        raise ValueError(f"setup did not end at a turn-0 roll (phase {env.game.phase}, turn {env.game.turn})")
    if list(env.game.setup_order[:n]) != sorted(range(n), key=lambda s: game["positions"][s]):
        raise ValueError("replayed setup order disagrees with the box-score pick positions")
    b56 = record["scenario"] == "base" and not record.get("cities_knights")
    if b56:
        from .builder_features import Position
        from .sequence_rows import SNAPSHOT_FEATURES
    seats = []
    for s in range(n):
        obs = env.observe(s)
        view = obs["view"]
        layout = st.Layout.from_view(view)
        own, opp = split_state(layout.flat_names, st.encode_view(view, layout).flat)
        seat = {"own": own, "opp": opp}
        if b56:
            values = Position.from_observation({**obs, "known_development_plays": {}}).feature_values()
            seat["b56"] = {k: float(values[k]) for k in SNAPSHOT_FEATURES if k != "own_turn"}
        seats.append(seat)
    out["seats"] = seats
    return out


def _job(args: tuple[str, dict[str, Any], bool]) -> dict[str, Any]:
    directory, game, with_state = args
    try:
        return setup_state(directory, game, with_state=with_state)
    except Exception as error:  # noqa: BLE001 - counted, never silently kept
        return {"error": f"{type(error).__name__}: {error}"}


def cell_games(cache: str | Path, cells: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """The study's decided homogeneous games of each named cell (same filter as ``seat_order.analyze``)."""
    games, _ = so.dedupe(so.load_cache(cache))
    by: dict[str, list] = defaultdict(list)
    for g in games:
        if so.decided(g) and so.homogeneous(g):
            name = " | ".join(map(str, (*so.cell_of(g), so.short_policy(g["seats"][0]))))
            if name in cells:
                by[name].append(g)
    return by


def extract(cache: str | Path, root: str | Path, output: str | Path, *, workers: int = 1,
            limit: int | None = None) -> dict[str, Any]:
    """Replay every game of the mediation cells through setup, and one reset per game for the board cells
    (``limit``: at most this many games per cell, for smoke runs)."""
    cells = list(MEDIATION_CELLS) + list(BOARD_CELLS)
    by = cell_games(cache, cells)
    if limit:
        by = {k: v[:limit] for k, v in by.items()}
    jobs, owners = [], []
    for name in cells:
        for g in by.get(name, []):
            if not g.get("replay_file"):
                continue
            jobs.append((str(Path(root) / g["dir"]), g, name in MEDIATION_CELLS))
            owners.append((name, g))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    errors: Counter = Counter()
    kept: Counter = Counter()
    with gzip.open(output / "state.jsonl.gz", "wt") as handle:
        handle.write(json.dumps({"extract_version": EXTRACT_VERSION, "cache": str(cache)}) + "\n")
        results = (ProcessPoolExecutor(max_workers=workers).map(_job, jobs, chunksize=16) if workers > 1
                   else map(_job, jobs))
        for i, ((name, g), res) in enumerate(zip(owners, results), start=1):
            if "error" in res:
                errors[(name, res["error"][:100])] += 1
                continue
            kept[name] += 1
            hand = [g["seat_rows"][s]["features"] if g.get("seat_rows") else None for s in range(g["players"])]
            handle.write(json.dumps({"cell": name, "players": g["players"], "positions": g["positions"],
                                     "winner": g["winner"], "cluster": so.cluster_of(g), "board_index":
                                     g["board_index"], "dir": g["dir"], "task_id": g["task_id"], "hand": hand,
                                     **res}) + "\n")
            if i % 2000 == 0:
                print(f"extract: {i}/{len(jobs)}", file=sys.stderr, flush=True)
    summary = {"games": dict(kept), "errors": {f"{c}: {e}": v for (c, e), v in errors.items()},
               "missing_replay": {name: sum(not g.get("replay_file") for g in by.get(name, [])) for name in cells}}
    (output / "extract.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_state(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list] = defaultdict(list)
    with gzip.open(path, "rt") as handle:
        header = json.loads(handle.readline())
        if header.get("extract_version") != EXTRACT_VERSION:
            raise ValueError(f"{path}: extract version {header.get('extract_version')} != {EXTRACT_VERSION}")
        for line in handle:
            r = json.loads(line)
            by[r["cell"]].append(r)
    return by


# ---------------------------------------------------------------------------
# Feature tensors


def tensor(games: list[dict[str, Any]], getter) -> tuple[np.ndarray, list[str]]:
    """(G, n, K) by pick position from per-seat sparse dicts ``getter(game, seat)``; union of names."""
    n = games[0]["players"]
    names = sorted({k for g in games for s in range(n) for k in getter(g, s)})
    index = {k: j for j, k in enumerate(names)}
    F = np.zeros((len(games), n, len(names)))
    for i, g in enumerate(games):
        for s, pos in enumerate(g["positions"]):
            for k, v in getter(g, s).items():
                F[i, pos, index[k]] = v
    return F, names


def pooled(d: dict[str, float]) -> dict[str, float]:
    """The compression module's ``pooled`` set (``groups.pooled_name``) of a sparse own-field dict."""
    from .compression.groups import pooled_name
    out: dict[str, float] = defaultdict(float)
    for k, v in d.items():
        out[pooled_name(k)] += v
    return dict(out)


def independent_columns(F: np.ndarray, tol: float = 1e-6) -> list[int]:
    """Columns with within-game variation that are not linear combinations of earlier kept ones (the
    conditional logit is identified only on within-game differences)."""
    G, n, K = F.shape
    X = (F - F.mean(axis=1, keepdims=True)).reshape(G * n, K)
    sd = X.std(axis=0)
    keep: list[int] = []
    basis = np.zeros((G * n, 0))
    for j in np.argsort(-sd, kind="stable"):
        if sd[j] < 1e-9:
            continue
        x = X[:, j] / sd[j]
        r = x - basis @ (basis.T @ x) if basis.shape[1] else x
        norm = np.linalg.norm(r)
        if norm > tol * math.sqrt(len(x)) * 1e3:
            keep.append(int(j))
            basis = np.column_stack([basis, r / norm])
    return sorted(keep)


def crossfit_pls(F: np.ndarray, won_pos: np.ndarray, clusters: Sequence[str], d: int, *, folds: int = 5,
                 seed: int = 20261203) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted PLS1 scores of the seat rows on 'this seat won' (``compression.fit.pls_weights``).

    Folds are whole board clusters; each fold's scores come from directions fitted on the other folds,
    with every component's sign aligned to the full-data fit, so the winner never shapes its own mediator.
    Returns (scores (G, n, d), full-data x-weights (K, d) on standardised columns)."""
    from .compression.fit import pls_weights
    G, n, K = F.shape
    X = F.reshape(G * n, K)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    y = np.zeros((G, n))
    y[np.arange(G), won_pos] = 1.0
    y = y.reshape(-1)
    w = np.ones(G * n)
    Wfull, cfull, Rfull = pls_weights(Z, y, w, d)
    full_scores = (Z.astype(np.float64) - cfull) @ Rfull[-1]
    names = sorted(set(clusters))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(names, rng.permutation(len(names)) % folds))
    fold = np.repeat(np.array([fold_of[c] for c in clusters]), n)
    out = np.zeros((G * n, Rfull[-1].shape[1]))
    for f in range(folds):
        test = fold == f
        if not test.any():
            continue
        _, c, R = pls_weights(Z[~test], y[~test], w[~test], d)
        R = R[-1]
        s = (Z[test].astype(np.float64) - c) @ R
        for j in range(min(R.shape[1], out.shape[1])):
            if np.corrcoef(s[:, j], full_scores[test, j])[0, 1] < 0:
                s[:, j] = -s[:, j]
        out[test, :R.shape[1]] = s
    return out.reshape(G, n, -1), Wfull


# ---------------------------------------------------------------------------
# Component labels for the decomposition

RESOURCES = so.RESOURCES


def component(name: str) -> str:
    """Readable state component of a mediation feature (hand-feature names, pooled/flat own fields, opponent
    aggregates, Builder-56)."""
    if name.startswith("opp_"):
        return "opponents' openings"
    if name.startswith("b56."):
        from .compression.groups import b56_group_of
        return f"B56 {b56_group_of(name[4:])}"
    if name.startswith("city.pips_"):
        return "city spot pips"
    if name.startswith("settlement.pips_"):
        return "settlement spot pips"
    field = name.rsplit(".", 1)[-1]
    if name in so.FEATURES or name in ("total_pips",):
        return {"diversity": "resource diversity", "port_3to1": "ports", "port_2to1_matching": "ports",
                "coastal": "coast"}.get(name, "spot pips")
    if "port" in field:
        return "ports"
    if field.startswith("pips_") or field == "land_hexes":
        return "spot pips"
    if field.startswith(("res_", "com_")) or field == "hand_count":
        return "starting hand"
    if field in ("kind_city", "cities", "kind_settlement", "settlements", "score_buildings", "public_vp",
                 "true_vp") or field.startswith(("cities_r0", "settlements_r0")):
        return "building kind (city vs settlement)" if "cit" in field else "building counts / VP"
    if field in ("x", "y"):
        return "location on the board"
    if field == "robber_adjacent" or "robber" in field:
        return "robber exposure"
    if field in ("roads", "ships", "longest_route") or field.startswith(("roads", "ships")):
        return "routes"
    if "island" in field or "fleet" in field or "gold" in field:
        return "Seafarers islands / gold"
    return "other own"


# ---------------------------------------------------------------------------
# Measurement: board-covariate variance reduction and power


def contrasts(winner_pos: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Per-game position contrasts (win indicators): last - first, last - fair, first - fair."""
    Y = np.zeros((len(winner_pos), n))
    Y[np.arange(len(winner_pos)), winner_pos] = 1.0
    return {"last_minus_first": Y[:, -1] - Y[:, 0], "last_minus_fair": Y[:, -1] - 1 / n,
            "first_minus_fair": Y[:, 0] - 1 / n}


def cluster_var(values: np.ndarray, clusters: Sequence[str]) -> float:
    """Cluster-robust variance of the mean (``measure.adjust.cluster_var``)."""
    from .measure.adjust import cluster_var as cv
    ids = np.unique(np.asarray(clusters), return_inverse=True)[1]
    return cv(np.asarray(values, float), ids)


def crossfit_linear(Z: np.ndarray, y: np.ndarray, clusters: Sequence[str], *, folds: int = 5, seed: int = 20261203,
                    grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)) -> tuple[np.ndarray, float]:
    """Out-of-fold ridge predictions of ``y`` from ``Z`` (folds = whole clusters; ridge strength chosen by an
    inner cluster split of the training folds). Returns (predictions, chosen-lambda median)."""
    names = sorted(set(clusters))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(names, rng.permutation(len(names)) % folds))
    fold = np.array([fold_of[c] for c in clusters])
    pred = np.zeros(len(y))
    lams = []

    def fit(Zt, yt, lam):
        mu, sd = Zt.mean(0), Zt.std(0)
        sd[sd < 1e-12] = 1.0
        X = (Zt - mu) / sd
        beta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (yt - yt.mean()))
        return lambda Zn: yt.mean() + ((Zn - mu) / sd) @ beta

    for f in range(folds):
        train, test = fold != f, fold == f
        if not test.any():
            continue
        inner = (fold[train] == (f + 1) % folds)
        best = None
        for lam in grid:
            model = fit(Z[train][~inner], y[train][~inner], lam)
            loss = float(np.mean((model(Z[train][inner]) - y[train][inner]) ** 2))
            if best is None or loss < best[0]:
                best = (loss, lam)
        lams.append(best[1])
        pred[test] = fit(Z[train], y[train], best[1])(Z[test])
    return pred, float(np.median(lams)) if lams else float("nan")


def variance_reduction(winner_pos: np.ndarray, n: int, Z: np.ndarray, clusters: Sequence[str], *,
                       seed: int = 20261203) -> dict[str, Any]:
    """Known-mean control variate for each position contrast c: c - (m(Z) - E[m(Z)]), m cross-fitted from
    board-only features. E[m] over the board generator can be computed from boards alone (no games), so the
    adjusted mean keeps the target; its variance is Var(c - m) instead of Var(c). Factor = Var(c)/Var(c - m)
    (cluster-robust), R2 = out-of-fold share of per-game variance explained."""
    out = {}
    for stat, c in contrasts(winner_pos, n).items():
        m, lam = crossfit_linear(Z, c, clusters, seed=seed)
        v0 = cluster_var(c, clusters)
        v1 = cluster_var(c - m + m.mean(), clusters)
        out[stat] = {"mean": float(c.mean()), "var_naive": v0, "var_adjusted": v1, "factor": v0 / v1 if v1 > 0 else None,
                     "oos_r2": float(1 - np.mean((c - m) ** 2) / np.var(c)), "lambda": lam,
                     "per_game_var": v0 * len(c), "iid_var": float(np.var(c)), "iid_var_adjusted": float(np.var(c - m))}
    return out


def board_icc(winner_pos: np.ndarray, n: int, clusters: Sequence[str]) -> dict[str, Any]:
    """Upper bound on what ANY board covariate can explain: the between-board share of a contrast's variance
    (one-way random-effects ANOVA on boards with several games each)."""
    out = {}
    ids = np.unique(np.asarray(clusters), return_inverse=True)[1]
    sizes = np.bincount(ids)
    if sizes.mean() < 1.5:   # too few boards with repeat games for a between-board estimate
        return {}
    for stat, c in contrasts(winner_pos, n).items():
        k = np.bincount(ids)
        means = np.bincount(ids, c) / k
        within = float(((c - means[ids]) ** 2).sum() / (len(c) - len(k)))
        n0 = (len(c) - (k ** 2).sum() / len(c)) / (len(k) - 1)
        between_ms = float((k * (means - c.mean()) ** 2).sum() / (len(k) - 1))
        tau2 = max((between_ms - within) / n0, 0.0)
        out[stat] = {"between_board_var": tau2, "within_var": within, "icc": tau2 / (tau2 + within),
                     "games_per_board": float(k.mean())}
    return out


def games_needed(per_game_var: float, effect: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return int(math.ceil(per_game_var * (z / effect) ** 2))


def mde(per_game_var: float, games: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return float(z * math.sqrt(per_game_var / games))


# ---------------------------------------------------------------------------
# Map dependence: position x board axis in the conditional logit


def interaction_fit(winner_pos: np.ndarray, n: int, axes: np.ndarray, axis_names: Sequence[str],
                    clusters: Sequence[str], *, draws: int = 200, seed: int = 20261203) -> dict[str, Any]:
    """Conditional logit: position dummies + position x axis (game-level axis scores, standardised).

    Coefficient pos_k:axis_a = change of position k's log-odds against the first picker per +1 SD of axis a
    (negative on a first-picker-edge board feature for the last picker = the edge grows). LR test of all
    interactions (iid, reference) and a cluster-bootstrap Wald test (``p_value``); board-cluster bootstrap CIs."""
    from .initial_placement_fit import clogit_loglik
    G = len(winner_pos)
    A = (axes - axes.mean(0)) / np.where(axes.std(0) > 1e-12, axes.std(0), 1.0)
    D = so._pos_dummies(G, n)
    inter = np.concatenate([D * A[:, None, a:a + 1] for a in range(A.shape[1])], axis=2)
    X = np.concatenate([D, inter], axis=2)
    names = [f"pos_{k}" for k in range(1, n)] + [f"pos_{k}:{a}" for a in axis_names for k in range(1, n)]
    b0, ok0 = so.clogit(D, winner_pos)
    b1, ok1 = so.clogit(X, winner_pos)
    lr = 2 * (clogit_loglik(X, winner_pos, b1) - clogit_loglik(D, winner_pos, b0))
    df = X.shape[2] - D.shape[2]
    ids, counts = so.cluster_draws(clusters, draws, seed)
    boot = []
    for c in counts:
        w = c[ids].astype(float)
        keep = w > 0
        try:
            b, ok = so.clogit(X[keep], winner_pos[keep], w[keep], b0=b1)
        except np.linalg.LinAlgError:
            continue
        if ok:
            boot.append(b)
    boot = np.array(boot)
    # Cluster-aware joint test: Wald statistic of the interaction block with the board-bootstrap covariance
    # (games on one board are not independent; the plain LR p-value is reported for reference only).
    wald, p_wald = None, None
    if len(boot) > 2 * df:
        block = slice(n - 1, X.shape[2])
        V = np.cov(boot[:, block], rowvar=False).reshape(df, df)
        bb = b1[block]
        wald = float(bb @ np.linalg.solve(V, bb))
        p_wald = so.chi2_sf(wald, df)
    return {"games": G, "lr": float(lr), "df": int(df), "p_value_lr_iid": so.chi2_sf(max(lr, 0.0), df),
            "wald_cluster": wald, "p_value": p_wald, "converged": ok0 and ok1, "draws": int(len(boot)),
            "coef": {k: float(v) for k, v in zip(names, b1)},
            "ci95": {k: so._pct(boot[:, j]) if len(boot) else None for j, k in enumerate(names)}}


# ---------------------------------------------------------------------------
# Analysis


def kind_split(own: dict[str, float]) -> dict[str, float]:
    """Per-resource pips of the seat's city and of its settlement(s), from its own building slots."""
    slots: dict[str, dict[str, float]] = defaultdict(dict)
    for k, v in own.items():
        if k.startswith("bld.r0."):
            slot, field = k.rsplit(".", 1)
            slots[slot][field] = v
    out: dict[str, float] = defaultdict(float)
    for fields in slots.values():
        kind = "city" if fields.get("kind_city") else "settlement" if fields.get("kind_settlement") else None
        if kind is None:
            continue
        for r in (*RESOURCES, "gold"):
            out[f"{kind}.pips_{r}"] += fields.get(f"pips_{r}", 0.0)
    return dict(out)


def has_city(games) -> bool:
    return any(k.endswith("kind_city") for g in games[:50] for seat in g["seats"] for k in seat["own"])


def _winner_pos(games):
    return np.array([g["positions"][g["winner"]] for g in games])


def state_sets(games: list[dict[str, Any]], *, seed: int) -> dict[str, tuple[np.ndarray, list[str], dict[str, str]]]:
    """Every mediation feature set of one cell: (F (G, n, K) by position, names, component of each name)."""
    out = {}
    F, names = tensor(games, lambda g, s: {k: g["hand"][s][k] for k in so.FEATURES})
    out["hand (box score)"] = (F, names, {k: component(k) for k in names})
    F, names = tensor(games, lambda g, s: pooled(g["seats"][s]["own"]))
    out["pooled own"] = (F, names, {k: component(k) for k in names})
    F2, names2 = tensor(games, lambda g, s: {**pooled(g["seats"][s]["own"]), **g["seats"][s]["opp"]})
    out["pooled own + opponents"] = (F2, names2, {k: component(k) for k in names2})
    if has_city(games):
        rest = [k for k in so.FEATURES if not k.startswith("pips_")]
        F, names = tensor(games, lambda g, s: {**{k: g["hand"][s][k] for k in rest},
                                               **kind_split(g["seats"][s]["own"])})
        out["hand, city/settlement split"] = (F, names, {k: component(k) for k in names})
    if "b56" in games[0]["seats"][0]:
        F, names = tensor(games, lambda g, s: {f"b56.{k}": v for k, v in g["seats"][s]["b56"].items()})
        out["Builder-56"] = (F, names, {k: component(k) for k in names})
    Ff, flat_names = tensor(games, lambda g, s: g["seats"][s]["own"])
    keep = [j for j in range(Ff.shape[2]) if Ff[:, :, j].std() > 1e-9]
    Ff, flat_names = Ff[:, :, keep], [flat_names[j] for j in keep]
    wp = _winner_pos(games)
    clusters = [g["cluster"] for g in games]
    for d in (2, 4):
        S, W = crossfit_pls(Ff, wp, clusters, d, seed=seed)
        comp = [f"PLS{c + 1}" for c in range(S.shape[2])]
        out[f"flat own -> PLS-{d} (cross-fitted)"] = (S, comp, {c: c for c in comp})
        if d == 4:
            loadings = []
            for c in range(W.shape[1]):
                top = np.argsort(-np.abs(W[:, c]))[:6]
                loadings.append([{"field": flat_names[j], "component": component(flat_names[j]),
                                  "weight": round(float(W[j, c]), 3)} for j in top])
            out["_pls_loadings"] = loadings  # type: ignore[assignment]
            out["_flat_fields"] = len(flat_names)  # type: ignore[assignment]
    return out


# Sets whose components get "alone" / "unique" shares (robust to collinearity, unlike the exact split).
GROUP_SETS = ("pooled own + opponents", "Builder-56", "hand, city/settlement split")


def _paired(a: dict[str, Any], b: dict[str, Any], key: str = "absorbed_overall") -> dict[str, Any]:
    """a - b of a statistic from two mediations on the same bootstrap draws (same seed and clusters)."""
    point = a["point"][key] - b["point"][key]
    da, db = a.get("draws", {}).get(key), b.get("draws", {}).get(key)
    if da is None or db is None:   # no bootstrap (draws 0, or every draw failed): point only
        return {"point": point, "ci95": None}
    m = min(len(da), len(db))      # same seed: the shorter run's draws are a prefix
    return {"point": point, "ci95": so._pct(da[:m] - db[:m])}


def group_shares(wp, F, names, comp, clusters, *, draws: int, seed: int, full: dict[str, Any]) -> dict[str, Any]:
    """Per component: the absorbed share with that component alone, and its unique share (full minus the
    share without it), paired with the full set's draws."""
    out = {}
    labels = sorted(set(comp.get(n, n) for n in names))
    for label in labels:
        cols = [j for j, n in enumerate(names) if comp.get(n, n) == label]
        other = [j for j in range(len(names)) if j not in cols]
        alone = so.mediation(wp, F[:, :, cols], clusters, [names[j] for j in cols], draws=draws, seed=seed,
                             keep_draws=True)
        if "point" not in alone:   # the point fit did not converge (e.g. a rare indicator alone)
            out[label] = {"fields": len(cols), "error": alone.get("error")}
            continue
        row = {"fields": len(cols), "alone": alone["point"].get("absorbed_overall"),
               "alone_ci95": alone["ci95"].get("absorbed_overall")}
        if other:
            drop = so.mediation(wp, F[:, :, other], clusters, [names[j] for j in other], draws=draws, seed=seed,
                                keep_draws=True)
            if "point" in drop:
                u = _paired(full, drop)
                row["unique"], row["unique_ci95"] = u["point"], u["ci95"]
        out[label] = row
    return out


def mediation_cell(games: list[dict[str, Any]], *, draws: int, seed: int, name: str = "") -> dict[str, Any]:
    """Every state set's mediation on one cell, all on the same bootstrap draws (paired differences)."""
    wp = _winner_pos(games)
    clusters = [g["cluster"] for g in games]
    sets = state_sets(games, seed=seed)
    result: dict[str, Any] = {"games": len(games), "pls_loadings": sets.pop("_pls_loadings"),
                              "flat_fields": sets.pop("_flat_fields"), "sets": {}}
    cell_seed = so.cell_seed(seed, name)
    fitted = {}
    for label, (F, names, comp) in sets.items():
        cols = independent_columns(F)
        F, names = F[:, :, cols], [names[j] for j in cols]
        r = so.mediation(wp, F, clusters, names, draws=draws, seed=cell_seed, groups=comp, keep_draws=True)
        r["fields"] = len(names)
        fitted[label] = r
        if label in GROUP_SETS and "point" in r:
            r["components"] = group_shares(wp, F, names, comp, clusters, draws=max(draws // 2, 20), seed=cell_seed,
                                           full=r)
        print(f"  {label}: {len(names)} fields, absorbed {r.get('point', {}).get('absorbed_overall')}",
              file=sys.stderr, flush=True)
    hand = fitted["hand (box score)"]
    for label, r in fitted.items():
        if label != "hand (box score)" and "point" in r and "point" in hand:
            r["minus_hand"] = _paired(r, hand)
    for r in fitted.values():
        r.pop("draws", None)
    result["sets"] = fitted
    return result


def board_matrix(games: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    names = sorted(set.intersection(*(set(g["board"]) for g in games)))
    Z = np.array([[g["board"][k] for k in names] + [g["spot_dominance"]] for g in games], float)
    return Z, names + ["spot_dominance"]


def measurement(by: dict[str, list[dict[str, Any]]], *, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"cells": {}}
    for name, games in sorted(by.items()):
        if len(games) < so.MIN_GAMES:
            continue
        n = games[0]["players"]
        wp = _winner_pos(games)
        clusters = [g["cluster"] for g in games]
        Z, znames = board_matrix(games)
        keep = Z.std(0) > 1e-9
        cell: dict[str, Any] = {"games": len(games), "clusters": len(set(clusters)), "players": n,
                                "board_features": [k for k, u in zip(znames, keep) if u]}
        if keep.any() and len(set(clusters)) >= 50:
            cell["variance_reduction"] = variance_reduction(wp, n, Z[:, keep], clusters, seed=seed)
        else:
            cell["variance_reduction"] = {s: {"per_game_var": cluster_var(c, clusters) * len(c), "factor": 1.0,
                                              "oos_r2": 0.0, "mean": float(c.mean()), "iid_var": float(np.var(c)),
                                              "iid_var_adjusted": float(np.var(c))}
                                          for s, c in contrasts(wp, n).items()}
            cell["note"] = "one fixed board: no board covariate can vary"
        cell["icc"] = board_icc(wp, n, clusters)
        out["cells"][name] = cell
        print(f"measurement {name}: {len(games)} games", file=sys.stderr, flush=True)
    return out


def power_tables(meas: dict[str, Any]) -> dict[str, Any]:
    """Games needed: 3p vs 4p last-picker penalty difference (3pp), and a 5pp position effect per Seafarers map.

    New runs are assumed to play one game per board (independent games), so the per-game variance is the
    plain variance of the contrast; "adjusted" uses the variance after the cross-fitted board control
    variate (known-mean form). Equal games at each player count for the 3p - 4p difference."""
    cells = meas["cells"]
    out: dict[str, Any] = {"h3p": [], "seafarers": []}

    def vg(cell, stat, adjusted):
        v = cells[cell]["variance_reduction"][stat]
        return v["iid_var_adjusted"] if adjusted else v["iid_var"]

    pairs = [("Base | base (random) | 3 | builder", "Base | base (random) | 4 | room_base_builder"),
             ("Base | base (random) | 3 | builder", "Base | base (random) | 4 | learned_base_builder")]
    for a, b in pairs:
        if a not in cells or b not in cells:
            continue
        for stat in ("last_minus_first", "last_minus_fair"):
            row = {"pair": f"{a} vs {b}", "stat": stat, "effect_pp": 3.0}
            for adj in (False, True):
                va, vb = vg(a, stat, adj), vg(b, stat, adj)
                key = "adjusted" if adj else "naive"
                row[f"per_count_{key}"] = games_needed(va + vb, 0.03)   # equal games at each player count
                row[f"total_{key}"] = 2 * row[f"per_count_{key}"]
                row[f"mde_existing_pp_{key}"] = 100 * mde(va * cells[b]["games"] / cells[a]["games"] + vb,
                                                          cells[b]["games"])
            out["h3p"].append(row)
    for name, cell in cells.items():
        if not name.startswith("Seafarers"):
            continue
        for stat in ("last_minus_first", "first_minus_fair"):
            row = {"cell": name, "stat": stat, "effect_pp": 5.0, "games_existing": cell["games"],
                   "estimate_pp": 100 * cell["variance_reduction"][stat]["mean"]}
            for adj in (False, True):
                key = "adjusted" if adj else "naive"
                row[key] = games_needed(vg(name, stat, adj), 0.05)
                row[f"mde_existing_pp_{key}"] = 100 * mde(vg(name, stat, adj), cell["games"])
            out["seafarers"].append(row)
    return out


def map_dependence(by: dict[str, list[dict[str, Any]]], *, draws: int, seed: int, axes: int = 4) -> dict[str, Any]:
    """Base random boards: PCA map axes (``measure.maps``) + the pre-registered spot dominance, then position x
    axis in the conditional logit, per table group (exploratory)."""
    from .measure.maps import name_axis, pca
    groups = {
        "Base 4p, real bots (builder, port_route_tuned, room, learned, trader)":
            [c for c in by if c.startswith("Base | base (random) | 4 |") and "explore" not in c],
        "Base 3p builder": ["Base | base (random) | 3 | builder"],
        "Base 4p explore Builder (sampled setups)": ["Base | base (random) | 4 | explore_base_builder"],
    }
    base_games = [g for c in by if c.startswith("Base | base (random)") for g in by[c]]
    if len({g["cluster"] for g in base_games}) < axes + 2:
        return {"error": "no Base random-board games extracted"}
    Z, znames = board_matrix(base_games)
    feat = [j for j, k in enumerate(znames) if k != "spot_dominance"]
    seen: dict[str, np.ndarray] = {}
    for g, row in zip(base_games, Z):
        seen.setdefault(g["cluster"], row)
    B = np.array(list(seen.values()))[:, feat]
    mu, sd = B.mean(0), B.std(0)
    sd[sd < 1e-9] = 1.0
    vt, share = pca((B - mu) / sd, axes)
    axis_info = []
    for i in range(len(vt)):
        text, parts = name_axis(vt[i], [znames[j] for j in feat])
        axis_info.append({"axis": f"axis{i + 1}", "name": text, "top": parts, "variance_share": float(share[i])})
    dom_corr = {}
    out: dict[str, Any] = {"axes": axis_info, "boards": len(B), "groups": {}}
    for label, cells in groups.items():
        games = [g for c in cells for g in by.get(c, [])]
        if len(games) < so.MIN_GAMES:
            continue
        n = games[0]["players"]
        Zg, _ = board_matrix(games)
        scores = ((Zg[:, feat] - mu) / sd) @ vt.T
        dom = Zg[:, -1:]
        wp = _winner_pos(games)
        clusters = [g["cluster"] for g in games]
        dom_corr[label] = [float(np.corrcoef(dom[:, 0], scores[:, i])[0, 1]) for i in range(scores.shape[1])]
        out["groups"][label] = {
            "players": n, "games": len(games),
            "spot_dominance": interaction_fit(wp, n, dom, ["spot_dominance"], clusters, draws=draws,
                                              seed=so.cell_seed(seed, label + "dom")),
            "pca_axes": interaction_fit(wp, n, scores, [a["axis"] for a in axis_info], clusters, draws=draws,
                                        seed=so.cell_seed(seed, label + "pca")),
            "spot_dominance_mean_sd": [float(dom.mean()), float(dom.std())]}
        print(f"map dependence {label}: {len(games)} games", file=sys.stderr, flush=True)
    out["spot_dominance_corr_with_axes"] = dom_corr
    return out


def analyze(directory: str | Path, *, draws: int = 100, seed: int = 20261203) -> dict[str, Any]:
    directory = Path(directory)
    by = load_state(directory / "state.jsonl.gz")
    result: dict[str, Any] = {"mediation": {}}
    for name in MEDIATION_CELLS:
        games = [g for g in by.get(name, []) if g.get("seats") and all(g["hand"])]
        if len(games) < so.MIN_GAMES:
            continue
        print(f"mediation {name}: {len(games)} games", file=sys.stderr, flush=True)
        result["mediation"][name] = mediation_cell(games, draws=draws, seed=seed, name=name)
    result["measurement"] = measurement(by, seed=seed)
    result["power"] = power_tables(result["measurement"])
    result["map_dependence"] = map_dependence(by, draws=max(draws, 200), seed=seed)
    (directory / "analysis.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seat-order study: compressed setup state, power, map axes")
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="replay the cells' games through setup (state + board features)")
    ex.add_argument("cache", help="seat_order games cache (games-cache.jsonl.gz)")
    ex.add_argument("--root", required=True, help="directory the cache's archive paths are relative to")
    ex.add_argument("--output", required=True)
    ex.add_argument("--workers", type=int, default=1)
    ex.add_argument("--limit", type=int, help="at most this many games per cell (smoke runs)")
    an = sub.add_parser("analyze", help="mediation by state set, variance reduction / power, map axes")
    an.add_argument("directory", help="the extract output directory")
    an.add_argument("--draws", type=int, default=100)
    an.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)
    if args.command == "extract":
        print(json.dumps(extract(args.cache, args.root, args.output, workers=args.workers, limit=args.limit), indent=1))
    else:
        analyze(args.directory, draws=args.draws, seed=args.seed)
        print(f"wrote {Path(args.directory) / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
