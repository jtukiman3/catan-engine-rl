"""Compare two runs: what about the positions differs, and which fields' win-weights shift.

For each feature set both runs have (pooled fields always, Builder-56 when both are Base), on the
fields they share:

- **Distribution shift:** per field the standardised mean difference A − B (game-weighted means,
  pooled row SD), with a 95% CI from resampling boards within each run. Shifts whose CI excludes 0
  are listed by size; per group, the mean |SMD| and how many fields shift.
- **Win-weight shift:** forward selection on both runs together picks a few informative fields;
  a logistic on those fields is fitted in each run separately (joint standardisation) and the
  coefficient differences get board-bootstrap CIs.

Rows can be restricted to the seats one policy played (``policy_a`` / ``policy_b``), so "what did
policy A's positions look like vs policy B's" is a direct question.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from . import fit as F
from .groups import b56_group_of, group_of, pool, pretty
from .report import jsonable, num, table, write_json

SHIFT_DRAWS = 1000
WEIGHT_BOOTS = 200
WEIGHT_K = 8


def _per_game(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[games, F] mean of each game's rows (``g`` = 0..games-1)."""
    games = int(g.max()) + 1
    count = np.bincount(g, minlength=games).astype(np.float64)
    out = np.zeros((games, X.shape[1]))
    np.add.at(out, g, X.astype(np.float64))
    return out / count[:, None]


def _board_samples(per_game: np.ndarray, board: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """[draws, F] board-bootstrap means of per-game rows."""
    inverse, counts = F.board_draws(board, draws, seed)
    totals = np.zeros((counts.shape[1], per_game.shape[1]))
    np.add.at(totals, inverse, per_game)
    n = np.bincount(inverse, minlength=counts.shape[1]).astype(np.float64)
    return (counts @ totals) / (counts @ n)[:, None]


def _rows(corpus, policy: str | None) -> np.ndarray:
    if policy is None:
        return np.arange(len(corpus.won))
    rows = np.flatnonzero(corpus.policy_of_row() == policy)
    if not len(rows):
        raise ValueError(f"policy {policy!r} played no seat in {corpus.meta['run']}")
    return rows


def _compact(game: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(game, return_inverse=True)
    return inverse


def compare_set(XA, XB, names, gA, gB, boardA, boardB, *, kind: str, seed: int,
                draws: int = SHIFT_DRAWS) -> dict[str, Any]:
    """Distribution and win-weight shifts for one feature set; ``g*`` compact game ids, ``board*`` per game."""
    pgA, pgB = _per_game(XA, gA), _per_game(XB, gB)
    mA, mB = pgA.mean(0), pgB.mean(0)
    wA, wB = F.game_weights(gA, len(boardA)), F.game_weights(gB, len(boardB))
    varA = np.average((XA.astype(np.float64) - mA) ** 2, axis=0, weights=wA)
    varB = np.average((XB.astype(np.float64) - mB) ** 2, axis=0, weights=wB)
    sd = np.sqrt((varA + varB) / 2)
    varying = sd > 1e-9
    sd_safe = np.where(varying, sd, 1.0)
    smd = (mA - mB) / sd_safe
    sA, sB = _board_samples(pgA, boardA, draws, seed), _board_samples(pgB, boardB, draws, seed + 1)
    samples = (sA - sB) / sd_safe
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    of = b56_group_of if kind == "b56" else group_of
    fields = [{"field": names[j], "label": pretty(names[j]), "group": of(names[j]), "mean_a": float(mA[j]),
               "mean_b": float(mB[j]), "smd": float(smd[j]), "lo": float(lo[j]), "hi": float(hi[j]),
               "shifted": bool(lo[j] > 0 or hi[j] < 0)} for j in np.flatnonzero(varying)]
    fields.sort(key=lambda f: -abs(f["smd"]))
    group_rows = []
    for g in dict.fromkeys(f["group"] for f in fields):
        members = [f for f in fields if f["group"] == g]
        group_rows.append({"group": g, "fields": len(members), "mean_abs_smd": float(np.mean([abs(f["smd"]) for f in members])),
                           "shifted": sum(f["shifted"] for f in members)})
    group_rows.sort(key=lambda r: -r["mean_abs_smd"])

    # win weights: fields chosen on both runs together, fitted per run
    keep = np.flatnonzero(varying)
    X = np.concatenate([XA[:, keep], XB[:, keep]])
    offset = int(boardA.max()) + 1 if len(boardA) else 0
    board_all = np.concatenate([boardA, boardB + offset])
    game_all = np.concatenate([gA, gB + len(boardA)])
    return {"fields": fields, "groups": group_rows, "_joint": (X, [names[j] for j in keep], board_all, game_all)}


def _weights(joint, yA, yB, seed: int, boots: int) -> dict[str, Any]:
    X, names, board_all, game_all = joint
    y = np.concatenate([yA, yB])
    rounds = np.zeros(len(y), dtype=np.int64)
    data = F.make_data(X, names, y, game_all, rounds, board_all, seed=seed)
    w, val, _ = data.splits(None)
    sel = F.forward_select(data.whole(), val, WEIGHT_K, w=w, screen=None if len(data.names) <= 64 else 16)
    cols = [data.names[j] for j in sel["order"]]
    idx = [names.index(c) for c in cols]
    mean, std = data.mean[[data.names.index(c) for c in cols]], data.std[[data.names.index(c) for c in cols]]
    Z = ((X[:, idx] - mean) / std).astype(np.float64)
    nA = len(yA)
    out = {}
    rng = np.random.default_rng(seed + 7)
    for label, rows in (("a", np.arange(nA)), ("b", np.arange(nA, len(y)))):
        g = _compact(game_all[rows])
        board = np.array([board_all[gg] for gg in np.unique(game_all[rows])])
        w = F.game_weights(g, len(board))
        beta = F.fit_small(Z[rows], list(range(len(cols))), y[rows], w)
        boards, inverse = np.unique(board, return_inverse=True)
        draws = []
        for _ in range(boots):
            mult = np.bincount(rng.integers(0, len(boards), len(boards)), minlength=len(boards)).astype(np.float64)
            wb = w * mult[inverse[g]]
            draws.append(F.fit_small(Z[rows], list(range(len(cols))), y[rows], wb, beta=beta)[1:])
        out[label] = (beta[1:], np.array(draws))
    diff = out["a"][1] - out["b"][1]
    lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
    return {"fields": [{"field": c, "label": pretty(c), "weight_a": float(out["a"][0][i]),
                        "weight_b": float(out["b"][0][i]), "diff": float(out["a"][0][i] - out["b"][0][i]),
                        "lo": float(lo[i]), "hi": float(hi[i]), "shifted": bool(lo[i] > 0 or hi[i] < 0)}
                       for i, c in enumerate(cols)],
            "note": f"logistic on {len(cols)} fields chosen by forward selection on both runs together; weights "
                    "are per joint-standard-deviation; CIs resample boards within each run "
                    f"({boots} refits)."}


def compare(directory_a: str | Path, directory_b: str | Path, *, out: str | Path | None = None,
            policy_a: str | None = None, policy_b: str | None = None, max_games: int | None = None,
            rows_per_game: int | None = None, seed: int | None = None, workers: int | None = None,
            cache: str | Path | bool | None = None, boots: int = WEIGHT_BOOTS, log=None) -> dict[str, Any]:
    from . import extract as ex
    started = time.time()
    seed = ex.DEFAULT_SEED if seed is None else seed
    kwargs = dict(rows_per_game=rows_per_game or ex.DEFAULT_ROWS_PER_GAME, max_games=max_games, seed=seed,
                  workers=workers, cache=cache, log=log)
    A, B = ex.extract(directory_a, **kwargs), ex.extract(directory_b, **kwargs)
    rA, rB = _rows(A, policy_a), _rows(B, policy_b)
    gA, gB = _compact(A.game[rA]), _compact(B.game[rB])
    boardA = np.array([A.games[g]["board_index"] for g in np.unique(A.game[rA])])
    boardB = np.array([B.games[g]["board_index"] for g in np.unique(B.game[rB])])
    sets = []
    if A.b56 is not None and B.b56 is not None:
        sets.append(("b56", A.b56[rA], B.b56[rB], A.b56_names))
    pa, na = pool(A.X[rA], A.names)
    pb, nb = pool(B.X[rB], B.names)
    common = [n for n in na if n in set(nb)]
    ia, ib = [na.index(n) for n in common], [nb.index(n) for n in common]
    sets.append(("pooled", pa[:, ia], pb[:, ib], common))
    result: dict[str, Any] = {
        "a": {"path": str(directory_a), "name": A.meta.get("name"), "policy": policy_a, "games": len(boardA),
              "rows": int(len(rA)), "lineup": A.meta.get("lineup"), "dropped": len(A.meta["dropped"])},
        "b": {"path": str(directory_b), "name": B.meta.get("name"), "policy": policy_b, "games": len(boardB),
              "rows": int(len(rB)), "lineup": B.meta.get("lineup"), "dropped": len(B.meta["dropped"])},
        "feature_sets": {}}
    for kind, XA, XB, names in sets:
        block = compare_set(XA, XB, names, gA, gB, boardA, boardB, kind=kind, seed=seed)
        block["win_weights"] = _weights(block.pop("_joint"), A.won[rA], B.won[rB], seed, boots)
        result["feature_sets"][kind] = block
        if log:
            log(f"compare [{kind}] done {time.time() - started:.0f}s")
    result["seconds"] = round(time.time() - started, 1)
    target = Path(directory_a) / f"compression-compare-{result['b']['name']}" if out is None else Path(out)
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "compare.json", result)
    (target / "COMPARE.md").write_text(format_compare(jsonable(result)))
    if log:
        log(f"wrote {target / 'COMPARE.md'}")
    return jsonable(result)


def format_compare(r: dict) -> str:
    a, b = r["a"], r["b"]
    side = lambda s: f"{s['name']}" + (f" (seats of {s['policy']})" if s["policy"] else " (all seats)")  # noqa: E731
    lines = [f"# State compression compare: A = {side(a)} vs B = {side(b)}", "",
             f"A: {a['games']} games, {a['rows']} rows. B: {b['games']} games, {b['rows']} rows. "
             "Positive = higher in A. Exploratory.", "", "## In plain language", ""]
    for kind, block in r["feature_sets"].items():
        shifted = [f for f in block["fields"] if f["shifted"]]
        top = ", ".join(f"{f['label']} {f['smd']:+.2f} SD" for f in shifted[:6]) or "none with a CI excluding 0"
        lines.append(f"- **{kind}**: {len(shifted)} of {len(block['fields'])} fields shift (95% CI excludes 0). "
                     f"Largest: {top}.")
        grp = ", ".join(f"{g['group']} {g['mean_abs_smd']:.2f}" for g in block["groups"][:4])
        lines.append(f"  By group (mean |SMD|): {grp}.")
        ww = [f for f in block["win_weights"]["fields"] if f["shifted"]]
        lines.append("  Win-weights that differ: " + (", ".join(
            f"{f['label']} {f['weight_a']:+.2f} vs {f['weight_b']:+.2f}" for f in ww) or "none (all CIs include 0)") + ".")
    lines.append("")
    for kind, block in r["feature_sets"].items():
        lines += [f"## {kind}: largest distribution shifts", ""]
        lines += table(["field", "group", "mean A", "mean B", "SMD A−B [95% CI]"],
                       [[f"`{f['field']}`", f["group"], num(f["mean_a"], 3), num(f["mean_b"], 3),
                         f"{f['smd']:+.3f} [{f['lo']:+.3f}, {f['hi']:+.3f}]"] for f in block["fields"][:20]])
        lines += ["", f"## {kind}: win-weights", "", block["win_weights"]["note"], ""]
        lines += table(["field", "weight A", "weight B", "A − B [95% CI]"],
                       [[f"`{f['field']}`", f"{f['weight_a']:+.3f}", f"{f['weight_b']:+.3f}",
                         f"{f['diff']:+.3f} [{f['lo']:+.3f}, {f['hi']:+.3f}]"] for f in block["win_weights"]["fields"]])
        lines.append("")
    lines.append(f"Total {r['seconds']}s.")
    return "\n".join(lines) + "\n"
