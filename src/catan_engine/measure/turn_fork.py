"""Exact counterfactual fork: draft placement vs post-setup turn-order tempo.

    PYTHONPATH=src python -m catan_engine.measure.turn_fork run --scenario base --players 4 \\
        --policy catan_engine.builder_params:port_route_tuned --boards 250 --seed 2026120421 --out DIR [--workers 4]
    PYTHONPATH=src python -m catan_engine.measure.turn_fork analyze DIR [--draws 2000]

On each random board the setup is played once with the standard snake order ``0, 1, .., n-1, n-1, .., 0``
(seat k drafts at pick position k) up to the exact end-of-setup state ``x0`` (``phase == "roll"``,
``turn == 0``). The environment and every agent are deep-copied into n branches; branch r sets
``current_player = normal_turn_player = r``, so seat ``(r + j) mod n`` rolls j-th in round 1 and turns proceed
``r, r+1, .. mod n`` (``SeafarersGame._complete_end_turn`` advances ``(anchor + 1) % n`` at 3-4 players). The
branches share every random stream at ``x0``; with ``isolated_dice_rng`` (default on) the k-th roll of the game
is the same in every branch, so branches differ only in who rolls it (common random numbers).

Seat k's post-setup roll order in branch r is ``m = (k - r) mod n`` (``m = 0`` rolls first). Across the n
branches of a board every draft seat k meets every roll order m once, on the same opening. With ``Y_b(k, m)``
the win indicator and ``p(k, m)`` its mean over boards:

- draft (placement) effect ``alpha(k) = mean_m p(k, m) - 1/n``;
- tempo effect ``beta(m) = mean_k p(k, m) - 1/n``;
- interaction ``gamma(k, m) = p(k, m) - mean_m - mean_k + mean``;

and the standard game's seat effect ``p(k, k) - 1/n`` (branch 0) = ``alpha(k) + beta(k) + gamma(k, k)``. In
log-odds the additive conditional logit ``eta = alpha_draft(k) + beta_tempo(m)`` (n - 1 + n - 1 parameters,
identified across the n Latin diagonals). Intervals: board-cluster bootstrap. The "setup representation blind
spot" is the share of ``alpha_draft`` that opening features at ``x0`` (pips per placement, resources, ports)
do NOT absorb (KHB, as in ``decouple``); the tempo effect cannot be absorbed by them (they do not vary over m).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

FORK_VERSION = 1
RESOURCE_OF = {"FIELDS": "grain", "MOUNTAINS": "ore", "PASTURE": "wool", "FOREST": "lumber", "HILLS": "brick",
               "GOLD": "gold"}
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}


def derive(base: int, label: str) -> int:
    return int(hashlib.sha256(f"{base}|{label}".encode()).hexdigest()[:12], 16)


def setup_complete(game) -> bool:
    return (game.setup_index >= len(game.setup_order) and game.phase == "roll" and game.turn == 0
            and game.winner is None)


def rotate_first_roller(env, r: int) -> None:
    """Make seat r roll first after setup (turn 0, phase roll); turns then cycle r, r+1, .. mod n."""
    game = env.game
    if not setup_complete(game):
        raise ValueError("rotate_first_roller needs the end-of-setup state (phase roll, turn 0)")
    if getattr(game, "paired_turns", False) or game.turn_rule == "classic" and len(game.players) >= 5:
        raise ValueError("turn forks are defined for 3-4 player games (cyclic turn order)")
    game.current_player = r
    game.normal_turn_player = r
    game.acting_players = [r]
    game.special_turn = False


def opening_features(game, picks: list[tuple[int, str]], ck: bool) -> list[dict[str, float]]:
    """Per seat at x0: pips per placement (settlement / city in C&K), by resource, diversity, ports."""
    n = len(game.players)
    first, second = ("settlement", "city") if ck else ("first", "second")
    out = [dict() for _ in range(n)]
    order = {s: [] for s in range(n)}
    for seat, vertex in picks:
        order[seat].append(vertex)
    for s in range(n):
        f = out[s]
        kinds = set()
        for label, vertex in zip((first, second), order[s][:2]):
            total = 0.0
            by = Counter()
            for h in game.board.adjacent_hexes(vertex):
                r = RESOURCE_OF.get(h.terrain.name)
                p = PIPS.get(h.number or 0, 0)
                if r and p:
                    by[r] += p
                    total += p
                    kinds.add(r)
            f[f"{label}_pips"] = total
            for r in RESOURCE_OF.values():
                f[f"{label}_pips_{r}"] = float(by[r])
        f["total_pips"] = f.get(f"{first}_pips", 0.0) + f.get(f"{second}_pips", 0.0)
        f["diversity"] = float(len(kinds))
        ports = list(game._ports_for(s)) if hasattr(game, "_ports_for") else []
        f["port_3to1"] = float(any(p.resource is None for p in ports))
        matching = {p.resource.name.lower() for p in ports if p.resource is not None}
        f["port_2to1_matching"] = float(any(f.get(f"{first}_pips_{r}", 0) + f.get(f"{second}_pips_{r}", 0) > 0
                                            for r in matching))
    return out


def _play(env, agents, observation) -> None:
    while env.actor is not None:
        actor = env.actor
        action = agents[actor].choose_action(observation)
        observation = env.step(actor, action)["observation"]


def fork_board(task: dict[str, Any]) -> dict[str, Any]:
    """Setup once, then the n rotated continuations. Worker entry point."""
    from ..headless import make_env, resolve_policy
    started = time.time()
    n = task["players"]
    env = make_env(task["scenario"], n, cities_knights=task["cities_knights"], max_steps=task["max_steps"],
                   fast=True, turn_rule=task["turn_rule"], board_seed=task["board_seed"],
                   isolated_dice_rng=task["isolated_dice_rng"])
    observation = env.reset(seed=task["seed"])
    agents = [resolve_policy(task["policies"][s])(task["seed"] * 1009 + s) for s in range(n)]
    for agent in agents:
        bind = getattr(agent, "bind_env", None)
        if bind is not None:
            bind(env)
    picks: list[tuple[int, str]] = []
    out: dict[str, Any] = {"board_index": task["board_index"], "board_seed": task["board_seed"],
                           "seed": task["seed"], "forks": [], "error": None}
    try:
        while not setup_complete(env.game):
            if env.actor is None:
                raise RuntimeError("game ended during setup")
            actor = env.actor
            action = agents[actor].choose_action(observation)
            if action.get("type") == "setup_settlement":
                picks.append((actor, action["vertex"]))
            observation = env.step(actor, action)["observation"]
        out["setup_steps"] = env.steps
        out["setup_order"] = list(env.game.setup_order)
        out["features"] = opening_features(env.game, picks, task["cities_knights"])
        snapshot = copy.deepcopy((env, agents))
    except Exception as error:  # noqa: BLE001
        out["error"] = f"setup: {type(error).__name__}: {str(error)[:200]}"
        return out
    for r in range(n):
        fenv, fagents = copy.deepcopy(snapshot)
        row: dict[str, Any] = {"rotation": r}
        try:
            rotate_first_roller(fenv, r)
            _play(fenv, fagents, fenv.observe())
            game = fenv.game
            row.update(winner=game.winner, turns=game.turn, steps=fenv.steps, truncated=fenv.truncated,
                       true_scores=[game._score(i, reveal_vp=True) for i in range(n)])
        except Exception as error:  # noqa: BLE001
            row["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        out["forks"].append(row)
    out["seconds"] = round(time.time() - started, 2)
    return out


def tasks_for(*, scenario: str, players: int, policies: Sequence[str], boards: int, seed: int,
              cities_knights: bool = False, turn_rule: str = "paired", max_steps: int = 5000,
              isolated_dice_rng: bool = True) -> list[dict[str, Any]]:
    return [{"board_index": b, "board_seed": derive(seed, f"board|{b}"), "seed": derive(seed, f"dice|{b}") % (2 ** 31),
             "scenario": scenario, "players": players, "policies": list(policies), "cities_knights": cities_knights,
             "turn_rule": turn_rule, "max_steps": max_steps, "isolated_dice_rng": isolated_dice_rng}
            for b in range(boards)]


def run(*, out: str | Path, scenario: str, players: int, policy: str | Sequence[str], boards: int, seed: int,
        cities_knights: bool = False, turn_rule: str = "paired", max_steps: int = 5000, isolated_dice_rng: bool = True,
        workers: int = 4, log=None) -> Path:
    """Play every board's fork set into ``out/forks.jsonl.gz`` (resumable: finished boards are kept)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policies = [policy] * players if isinstance(policy, str) else list(policy)
    meta = {"fork_version": FORK_VERSION, "scenario": scenario, "players": players, "policies": policies,
            "boards": boards, "seed": seed, "cities_knights": cities_knights, "turn_rule": turn_rule,
            "max_steps": max_steps, "isolated_dice_rng": isolated_dice_rng}
    spec_path = out / "fork_spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != meta:
        raise ValueError(f"{out} holds a different fork spec")
    spec_path.write_text(json.dumps(meta, indent=1))
    path = out / "forks.jsonl.gz"
    done = {r["board_index"] for r in read_forks(out)} if path.exists() else set()
    todo = [t for t in tasks_for(scenario=scenario, players=players, policies=policies, boards=boards, seed=seed,
                                 cities_knights=cities_knights, turn_rule=turn_rule, max_steps=max_steps,
                                 isolated_dice_rng=isolated_dice_rng) if t["board_index"] not in done]
    if log:
        log(f"turn_fork {scenario} {players}p: {len(todo)} boards to play ({len(done)} done), {workers} workers")
    previous = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = "0"   # the Builder iterates string sets
    try:
        with gzip.open(path, "at") as handle:
            if workers > 1:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
                    for k, res in enumerate(pool.map(fork_board, todo, chunksize=1)):
                        handle.write(json.dumps(res) + "\n")
                        handle.flush()
                        if log and (k + 1) % 25 == 0:
                            log(f"  {k + 1}/{len(todo)} boards")
            else:
                for res in map(fork_board, todo):
                    handle.write(json.dumps(res) + "\n")
    finally:
        if previous is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = previous
    return out


def read_forks(directory: str | Path) -> list[dict[str, Any]]:
    rows, seen = [], set()
    path = Path(directory) / "forks.jsonl.gz"
    if not path.exists():
        return rows
    with gzip.open(path, "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["board_index"] in seen:
                continue
            seen.add(r["board_index"])
            rows.append(r)
    return sorted(rows, key=lambda r: r["board_index"])


# ====================================================================== analysis

def win_cube(rows: list[dict[str, Any]], n: int) -> tuple[np.ndarray, list[int], dict[str, int]]:
    """Y[b, k, m] for boards whose n forks all finished with a winner."""
    Ys, kept = [], []
    skipped = Counter()
    for r in rows:
        if r.get("error"):
            skipped["setup_error"] += 1
            continue
        forks = {f["rotation"]: f for f in r["forks"]}
        if len(forks) != n or any(f.get("error") for f in forks.values()):
            skipped["fork_error"] += 1
            continue
        if any(f.get("winner") is None for f in forks.values()):
            skipped["no_winner"] += 1
            continue
        Y = np.zeros((n, n))
        for rot, f in forks.items():
            w = int(f["winner"])
            Y[w, (w - rot) % n] = 1.0
        Ys.append(Y)
        kept.append(r["board_index"])
    return np.array(Ys).reshape(-1, n, n), kept, dict(skipped)


def decompose(p: np.ndarray) -> dict[str, np.ndarray]:
    """Two-way decomposition of the (k, m) win-share table (..., n, n)."""
    n = p.shape[-1]
    rows = p.mean(axis=-1)
    cols = p.mean(axis=-2)
    grand = p.mean(axis=(-1, -2))[..., None, None]
    gamma = p - rows[..., :, None] - cols[..., None, :] + grand
    diag = np.diagonal(p, axis1=-2, axis2=-1)
    return {"alpha": rows - 1.0 / n, "beta": cols - 1.0 / n, "gamma": gamma, "standard": diag - 1.0 / n,
            "gamma_diag": np.diagonal(gamma, axis1=-2, axis2=-1)}


def _design(n: int, features: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per fork-game rows: X (n seats, 2(n-1) dummies [+ features]); fork r: seat k has m = (k - r) mod n."""
    Xs = []
    for r in range(n):
        X = np.zeros((n, 2 * (n - 1)))
        for k in range(n):
            m = (k - r) % n
            if k:
                X[k, k - 1] = 1
            if m:
                X[k, n - 1 + m - 1] = 1
        Xs.append(X)
    return np.array(Xs)


def logit_fit(Y: np.ndarray, *, features: np.ndarray | None = None, w: np.ndarray | None = None,
              b0: np.ndarray | None = None) -> np.ndarray:
    """Additive clogit over all fork games: eta = alpha(k) + beta(m) [+ features of seat k]."""
    from .decouple import clogit
    B, n, _ = Y.shape
    base = _design(n)                                   # (n forks, n seats, K)
    X = np.broadcast_to(base[None], (B, n, n, base.shape[-1]))
    if features is not None:                            # (B, n seats, F) same in every fork
        F = np.broadcast_to(features[:, None], (B, n, n, features.shape[-1]))
        X = np.concatenate([X, F], axis=-1)
    # outcome per fork r: the winner seat k with Y[b, k, (k - r) % n]
    Yg = np.zeros((B, n, n))
    for r in range(n):
        for k in range(n):
            Yg[:, r, k] = Y[:, k, (k - r) % n]
    Xg = X.reshape(B * n, n, -1)
    Yg = Yg.reshape(B * n, n)
    wg = None if w is None else np.repeat(w, n)
    b, _, _ = clogit(Xg, Yg, wg, b0, max_iter=60 if b0 is None else 8)
    return b


def unpack_logit(b: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.concatenate([[0.0], b[:n - 1]])
    t = np.concatenate([[0.0], b[n - 1:2 * (n - 1)]])
    return a - a.mean(), t - t.mean()


def analyze(directory: str | Path, *, draws: int = 2000, khb_draws: int = 300, seed: int = 20261204,
            write: bool = True) -> dict[str, Any]:
    from .decouple import ELO, _ci, effect_block, legendre, summarize
    directory = Path(directory)
    meta = json.loads((directory / "fork_spec.json").read_text())
    n = meta["players"]
    rows = read_forks(directory)
    Y, kept, skipped = win_cube(rows, n)
    B = len(Y)
    if B < 5:
        raise ValueError(f"{directory}: only {B} complete boards")
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, B, B) for _ in range(draws)]
    p = Y.mean(axis=0)
    point = decompose(p)
    boot_p = np.array([Y[i].mean(axis=0) for i in idx])
    boot = decompose(boot_p)
    P1, P2 = legendre(n)
    res: dict[str, Any] = {"fork_version": FORK_VERSION, "spec": meta, "boards": B, "fork_games": B * n,
                           "skipped": skipped, "draws": draws, "seed": seed, "players": n,
                           "table": p.tolist()}

    def vec(name, scale=1.0):
        return [summarize(scale * point[name][k], scale * boot[name][:, k]) for k in range(n)]

    res["winshare"] = {
        "alpha_draft": vec("alpha"), "beta_tempo": vec("beta"), "standard_seat": vec("standard"),
        "gamma_diag": vec("gamma_diag"),
        "gamma": [[summarize(point["gamma"][k, m], boot["gamma"][:, k, m]) for m in range(n)] for k in range(n)],
        "draft_last_first": summarize(point["alpha"][-1] - point["alpha"][0], boot["alpha"][:, -1] - boot["alpha"][:, 0]),
        "tempo_last_first": summarize(point["beta"][-1] - point["beta"][0], boot["beta"][:, -1] - boot["beta"][:, 0]),
        "standard_last_first": summarize(point["standard"][-1] - point["standard"][0],
                                         boot["standard"][:, -1] - boot["standard"][:, 0]),
    }
    # share of the standard seat effect explained by draft vs tempo (sum of squares on the diagonal)
    ss = lambda v: float((v ** 2).sum())
    res["winshare"]["standard_ss"] = ss(point["standard"])
    res["winshare"]["draft_ss"] = ss(point["alpha"])
    res["winshare"]["tempo_ss"] = ss(point["beta"])
    res["winshare"]["gamma_rms"] = float(np.sqrt((point["gamma"] ** 2).mean()))
    noise = float(np.mean(boot["gamma"].var(axis=0)))
    res["winshare"]["gamma_rms_debiased"] = float(np.sqrt(max(0.0, (point["gamma"] ** 2).mean() - noise)))
    # log-odds: additive clogit
    b = logit_fit(Y)
    alpha, beta = unpack_logit(b, n)
    ab, bb = [], []
    for i in idx:
        w = np.bincount(i, minlength=B).astype(float)
        bd = logit_fit(Y, w=w, b0=b)
        a_, t_ = unpack_logit(bd, n)
        ab.append(a_)
        bb.append(t_)
    ab, bb = np.array(ab), np.array(bb)
    res["logodds"] = {
        "alpha_draft": [summarize(alpha[k], ab[:, k]) for k in range(n)],
        "beta_tempo": [summarize(beta[k], bb[:, k]) for k in range(n)],
        "draft_last_first": effect_block(alpha[-1] - alpha[0], ab[:, -1] - ab[:, 0], n),
        "tempo_last_first": effect_block(beta[-1] - beta[0], bb[:, -1] - bb[:, 0], n),
        "draft_lin": summarize(alpha @ P1, ab @ P1), "tempo_lin": summarize(beta @ P1, bb @ P1),
        "draft_quad": summarize(alpha @ P2, ab @ P2) if n >= 3 else None,
        "tempo_quad": summarize(beta @ P2, bb @ P2) if n >= 3 else None,
        "draft_rms_elo": ELO * float(np.sqrt(max(0.0, (alpha ** 2).mean() - np.trace(np.cov(ab.T)) / n))),
        "tempo_rms_elo": ELO * float(np.sqrt(max(0.0, (beta ** 2).mean() - np.trace(np.cov(bb.T)) / n))),
    }
    # Setup representation blind spot: KHB on alpha_draft with x0 opening features
    res["khb"] = fork_khb(rows, kept, Y, n, ck=meta["cities_knights"], draws=min(khb_draws, draws), seed=seed)
    if write:
        from .report import write as write_report
        write_report(directory, "TURN_FORK", res, fork_lines(res))
    return res


def fork_khb(rows, kept, Y, n, *, ck: bool, draws: int, seed: int) -> dict[str, Any]:
    from .decouple import _ci, summarize
    by = {r["board_index"]: r for r in rows}
    first, second = ("settlement", "city") if ck else ("first", "second")
    sets = {"total_pips": ["total_pips"], "placement_split": [f"{first}_pips", f"{second}_pips"],
            "opening_split": [f"{lab}_pips_{r}" for lab in (first, second) for r in RESOURCE_OF.values()]
            + ["diversity", "port_3to1", "port_2to1_matching"]}
    out: dict[str, Any] = {}
    B = len(kept)
    rng = np.random.default_rng(seed + 7)
    idx = [rng.integers(0, B, B) for _ in range(draws)]
    seat_dummies = np.eye(n)[:, 1:]  # draft position k = seat k
    for label, cols in sets.items():
        F = np.array([[[by[b]["features"][s].get(c, 0.0) for c in cols] for s in range(n)] for b in kept])
        sd = F.reshape(-1, len(cols)).std(axis=0) + 1e-9
        F = F / sd
        # residualize on the draft dummies (the key variable; tempo varies within board, features do not)
        A = np.concatenate([np.ones((n, 1)), seat_dummies], axis=1)
        Af = np.tile(A, (B, 1))
        coef, *_ = np.linalg.lstsq(Af, F.reshape(-1, len(cols)), rcond=None)
        Fr = (F.reshape(-1, len(cols)) - Af @ coef).reshape(B, n, len(cols))
        bt = logit_fit(Y, features=Fr)
        bd = logit_fit(Y, features=F)
        at, tt = unpack_logit(bt, n)
        ad, td = unpack_logit(bd, n)
        tl, dl = [], []
        for i in idx:
            w = np.bincount(i, minlength=B).astype(float)
            a1, _ = unpack_logit(logit_fit(Y, features=Fr, w=w, b0=bt), n)
            a2, _ = unpack_logit(logit_fit(Y, features=F, w=w, b0=bd), n)
            tl.append(a1[-1] - a1[0])
            dl.append(a2[-1] - a2[0])
        tl, dl = np.array(tl), np.array(dl)
        total, direct = at[-1] - at[0], ad[-1] - ad[0]
        rms_t, rms_d = float(np.sqrt((at ** 2).mean())), float(np.sqrt((ad ** 2).mean()))
        out[label] = {"mediators": cols, "draft_last_first_total": summarize(total, tl),
                      "draft_last_first_direct": summarize(direct, dl),
                      "absorbed_share_last_first": (1 - direct / total) if abs(total) > 1e-9 else None,
                      "draft_rms_total": rms_t, "draft_rms_direct": rms_d,
                      "absorbed_share_rms": (1 - rms_d / rms_t) if rms_t > 1e-9 else None,
                      "blind_spot_share_rms": (rms_d / rms_t) if rms_t > 1e-9 else None,
                      "tempo_total": tt.tolist(), "tempo_direct": td.tolist(),
                      "mediator_coef": dict(zip(cols, bd[2 * (n - 1):].tolist()))}
    return out


def fork_lines(res: dict[str, Any]) -> list[str]:
    from ..compression.report import table
    from .decouple import _ci_s
    n = res["players"]
    s = res["spec"]
    L = [f"# Turn-order fork: {s['scenario']} {n}p, {', '.join(sorted(set(p.rpartition(':')[2] for p in s['policies'])))}",
         "", f"{res['boards']} boards x {n} forks = {res['fork_games']} games (skipped {res['skipped']}); "
             f"board bootstrap {res['draws']} draws; shared dice stream {s['isolated_dice_rng']}.", "",
         "Win share (pp vs fair) by draft position k (alpha, averaged over roll orders) and post-setup roll order "
         "m (beta, averaged over draft positions); standard = the normal game (m = k).", ""]
    w = res["winshare"]
    rows = [[k, _ci_s(w["alpha_draft"][k], 1, 100), _ci_s(w["beta_tempo"][k], 1, 100),
             _ci_s(w["gamma_diag"][k], 1, 100), _ci_s(w["standard_seat"][k], 1, 100)] for k in range(n)]
    L += table(["k / m", "draft alpha(k)", "tempo beta(m)", "gamma(k,k)", "standard seat"], rows) + [""]
    L += [f"- last - first: draft {_ci_s(w['draft_last_first'], 1, 100)} pp, tempo "
          f"{_ci_s(w['tempo_last_first'], 1, 100)} pp, standard {_ci_s(w['standard_last_first'], 1, 100)} pp",
          f"- sums of squares: standard {1e4 * w['standard_ss']:.1f}, draft {1e4 * w['draft_ss']:.1f}, tempo "
          f"{1e4 * w['tempo_ss']:.1f} (pp^2); interaction RMS {100 * w['gamma_rms']:.2f} pp (noise-debiased "
          f"{100 * w['gamma_rms_debiased']:.2f} pp)", ""]
    lo = res["logodds"]
    L += ["Additive conditional logit (log-odds, zero-sum):", ""]
    L += table(["k / m", "alpha_draft(k)", "beta_tempo(m)"],
               [[k, _ci_s(lo["alpha_draft"][k]), _ci_s(lo["beta_tempo"][k])] for k in range(n)]) + [""]
    L += [f"- draft last-first: {_ci_s(lo['draft_last_first']['logodds'])} log-odds, "
          f"{_ci_s(lo['draft_last_first']['elo'], 0)} Elo, AME_sym {_ci_s(lo['draft_last_first']['ame_sym'], 1, 100)} pp",
          f"- tempo last-first: {_ci_s(lo['tempo_last_first']['logodds'])} log-odds, "
          f"{_ci_s(lo['tempo_last_first']['elo'], 0)} Elo, AME_sym {_ci_s(lo['tempo_last_first']['ame_sym'], 1, 100)} pp",
          f"- Legendre: draft L1 {_ci_s(lo['draft_lin'])}, L2 {_ci_s(lo['draft_quad'])}; tempo L1 "
          f"{_ci_s(lo['tempo_lin'])}, L2 {_ci_s(lo['tempo_quad'])}; debiased RMS draft {lo['draft_rms_elo']:.0f} Elo, "
          f"tempo {lo['tempo_rms_elo']:.0f} Elo", ""]
    L += ["Setup representation blind spot (KHB on alpha_draft with x0 opening features):", ""]
    L += table(["mediators", "draft last-first total", "direct", "absorbed (last-first)", "absorbed (RMS)",
                "blind spot (RMS)"],
               [[k, _ci_s(v["draft_last_first_total"]), _ci_s(v["draft_last_first_direct"]),
                 _p(v["absorbed_share_last_first"]), _p(v["absorbed_share_rms"]), _p(v["blind_spot_share_rms"])]
                for k, v in res["khb"].items()]) + [""]
    return L


def _p(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def main(argv: list[str] | None = None) -> int:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "2")
    parser = argparse.ArgumentParser(prog="python -m catan_engine.measure.turn_fork")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--scenario", default="base")
    r.add_argument("--players", type=int, default=4)
    r.add_argument("--policy", required=True, nargs="+", help="one policy (homogeneous) or one per seat")
    r.add_argument("--boards", type=int, default=250)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--cities-knights", action="store_true")
    r.add_argument("--max-steps", type=int, default=5000)
    r.add_argument("--no-isolated-dice", action="store_true")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("analyze")
    a.add_argument("directory", type=Path)
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--khb-draws", type=int, default=300)
    args = parser.parse_args(argv)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

    if args.command == "run":
        policy = args.policy[0] if len(args.policy) == 1 else args.policy
        run(out=args.out, scenario=args.scenario, players=args.players, policy=policy, boards=args.boards,
            seed=args.seed, cities_knights=args.cities_knights, max_steps=args.max_steps,
            isolated_dice_rng=not args.no_isolated_dice, workers=min(args.workers, 4), log=log)
        return 0
    analyze(args.directory, draws=args.draws, khb_draws=args.khb_draws)
    print((args.directory / "TURN_FORK.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
