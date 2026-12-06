"""Counterfactual dice: re-play a recorded game from snapshots with fresh chance and the same policies.

For a sampled task of an experiment directory the game is played live again
(same seeds, same policies, so it reproduces the stored game; checked against
the stored replay fingerprint). At each snapshot (``round`` 0 = the first roll
after setup, round r = before the first roll of round r + 1, i.e. after r
complete rounds) the whole state, policies included, is serialised. Each of
``k`` continuations restores it, re-seeds only what is still random and plays
to the end:

- the engine RNG (dice, event die, stolen cards) gets a fresh seed;
- the development deck is reshuffled (every remaining card is equally likely);
- each C&K progress deck reshuffles only its still-shuffled original block
  (cards returned to the bottom keep their known order);
- the unrevealed fog bag is re-dealt: terrains shuffled over the hidden
  hexes, numbers shuffled over the hidden numbered ones (the generator's own
  law); a Greater Catan number supply is reshuffled.

Policies keep their own state and RNG (the snapshot copies them), so a
continuation answers "same players, same position, other dice". The mean
win over continuations estimates P(win | snapshot). With ``check`` a
continuation that keeps the original RNG and decks must reproduce the live
game exactly (same final fingerprint).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .model import Terrain
from .seafarers import SeafarersGame

_ACTIVE_DRAWS: Counter | None = None
_ORIGINAL_DRAW = SeafarersGame._draw_progress


def _counted_draw(self, pid, track):  # class-level patch, active only inside this module's workers
    if _ACTIVE_DRAWS is not None and self.progress_decks[track]:
        _ACTIVE_DRAWS[track] += 1
    return _ORIGINAL_DRAW(self, pid, track)


def _install_draw_counter() -> None:
    SeafarersGame._draw_progress = _counted_draw


def reseed(game: SeafarersGame, seed: int, progress_drawn: dict[str, int], progress_initial: dict[str, int]) -> None:
    """Fresh chance for everything not yet revealed (see the module docstring)."""
    rng = random.Random(seed)
    game.rng = random.Random(rng.getrandbits(64))
    if "dice_rng" in vars(game):  # isolated dice stream: future rolls are chance too, never the real game's
        game.dice_rng = random.Random(rng.getrandbits(64))
    rng.shuffle(game.development_deck)
    for track, deck in game.progress_decks.items():
        shuffled = max(0, progress_initial[track] - progress_drawn.get(track, 0))
        head = deck[:shuffled]
        rng.shuffle(head)
        deck[:shuffled] = head
    hidden = sorted(h for h in game.fog_truth if h not in game.discovered_fog)
    if hidden:
        terrains = [game.fog_truth[h][0] for h in hidden]
        numbers = [game.fog_truth[h][1] for h in hidden if game.fog_truth[h][1] is not None]
        rng.shuffle(terrains)
        rng.shuffle(numbers)
        for h, terrain in zip(hidden, terrains):
            number = None if terrain in (Terrain.SEA, Terrain.DESERT) else numbers.pop()
            game.fog_truth[h] = (terrain, number)
        if numbers:
            raise RuntimeError("fog bag inconsistent: numbers left over")
    if getattr(game, "number_supply", None):
        rng.shuffle(game.number_supply)


def _setup(spec: dict[str, Any], row: dict[str, Any]):
    from .headless import make_env, resolve_policy
    rules = spec["rules"]
    env = make_env(rules["scenario"], rules["players"], cities_knights=rules["cities_knights"],
                   target_score=rules["target_vp"], domestic_trade=rules["domestic_trade"],
                   max_steps=rules["max_steps"], fast=True, turn_rule=rules["turn_rule"],
                   backend="python", board_seed=row.get("board_seed"))
    observation = env.reset(seed=row["seed"])
    agents = [resolve_policy(name)(row["seed"] * 1009 + seat) for seat, name in enumerate(row["seats"])]
    return env, agents, observation


def _play_out(env, agents, observation) -> dict[str, Any]:
    while env.actor is not None:
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    game = env.game
    return {"winner": game.winner, "scores": [game._score(i, reveal_vp=True) for i in range(len(game.players))],
            "steps": env.steps, "turns": game.turn, "truncated": env.truncated}


def _rolls(game: SeafarersGame) -> int:
    return sum(game.roll_counts.values())


class Diverged(RuntimeError):
    """The live re-play did not reproduce the stored game (changed code, or a wall-clock policy)."""


def counterfactual_game(spec: dict[str, Any], row: dict[str, Any], *, rounds: list[int], k: int,
                        check: bool, expected_fingerprint: str | None,
                        allow_divergence: bool = False) -> dict[str, Any]:
    """Continuations from the snapshots of one re-played game.

    If the re-play does not reproduce ``expected_fingerprint`` the snapshots belong to another game than
    the stored one, so this raises ``Diverged`` before any continuation is played. ``allow_divergence``
    keeps the re-played game instead (``live.reproduced`` false): it is then a fresh game of the same
    policies, usable for policies that cannot reproduce (a wall-clock search cap), but its stored luck
    and result do not describe it; ``summarize`` leaves such games out unless asked.
    """
    global _ACTIVE_DRAWS
    _install_draw_counter()
    env, agents, observation = _setup(spec, row)
    n = len(row["seats"])
    progress_initial = {track: len(deck) for track, deck in env.game.progress_decks.items()}
    draws = Counter()
    wanted = sorted(set(rounds))
    snapshots = []
    while env.actor is not None:
        game = env.game
        if wanted and game.phase == "roll" and _rolls(game) % n == 0 and _rolls(game) // n >= wanted[0]:
            done = _rolls(game) // n
            while wanted and wanted[0] <= done:
                target = wanted.pop(0)
                if target == done:
                    snapshots.append({"round": target, "step": env.steps, "drawn": dict(draws),
                                      "blob": pickle.dumps((env, agents, observation))})
        _ACTIVE_DRAWS = draws
        try:
            actor = env.actor
            observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
        finally:
            _ACTIVE_DRAWS = None
    game = env.game
    live = {"winner": game.winner, "scores": [game._score(i, reveal_vp=True) for i in range(n)],
            "steps": env.steps, "turns": game.turn, "truncated": env.truncated,
            "rounds_played": _rolls(game) // n}
    fingerprint = env.fingerprint()
    live["reproduced"] = expected_fingerprint is not None and fingerprint == expected_fingerprint
    if not live["reproduced"] and not allow_divergence:
        raise Diverged(f"re-play of {row['task_id']} did not reproduce the stored game "
                       f"({'no stored fingerprint' if expected_fingerprint is None else 'fingerprint differs'})")
    out = {"task_id": row["task_id"], "board_index": row["board_index"], "rotation": row["rotation"],
           "seats": row["seats"], "live": live, "snapshots": []}
    for snap in snapshots:
        entry = {"round": snap["round"], "step": snap["step"], "continuations": []}
        if check:
            env2, agents2, obs2 = pickle.loads(snap["blob"])
            result = _play_out(env2, agents2, obs2)
            entry["exact_replay"] = env2.fingerprint() == fingerprint and result["winner"] == live["winner"]
        for j in range(k):
            env2, agents2, obs2 = pickle.loads(snap["blob"])
            seed = int(hashlib.sha256(f"{row['task_id']}|{snap['round']}|{j}".encode()).hexdigest()[:12], 16)
            reseed(env2.game, seed, snap["drawn"], progress_initial)
            entry["continuations"].append(_play_out(env2, agents2, obs2))
        out["snapshots"].append(entry)
    return out


def _worker(args):
    spec, row, rounds, k, check, fingerprint, allow_divergence = args
    try:
        return counterfactual_game(spec, row, rounds=rounds, k=k, check=check, expected_fingerprint=fingerprint,
                                   allow_divergence=allow_divergence)
    except Diverged as error:
        return {"task_id": row["task_id"], "error": str(error), "diverged": True}
    except Exception as error:
        return {"task_id": row["task_id"], "error": f"{type(error).__name__}: {str(error)[:300]}"}


def sample_rows(directory: Path, boards: int) -> list[dict[str, Any]]:
    from .luck import read_slim_rows
    rows = [r for r in read_slim_rows(directory) if r["outcome"] == "completed"]
    chosen = sorted({r["board_index"] for r in rows})[:boards]
    return [r for r in rows if r["board_index"] in set(chosen)]


def _resume_config(output: Path, config: dict[str, Any]) -> None:
    """Results in ``output`` may be resumed only with the same source and continuation settings
    (stored beside it as ``<output>.config.json``)."""
    path = output.with_name(output.name + ".config.json")
    has_results = output.exists() and output.stat().st_size > 0
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != config:
            changed = sorted(key for key in set(stored) | set(config) if stored.get(key) != config.get(key))
            raise ValueError(f"{output} was made with other settings ({', '.join(changed)}); use a new --output")
    elif has_results:
        raise ValueError(f"{output} has results but no {path.name}: cannot check it is the same run; "
                         "use a new --output")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=1) + "\n")


def run_directory(directory: Path, output: Path, *, boards: int, k: int, rounds: list[int], workers: int = 1,
                  check: bool = True, check_games: int = 8, allow_divergence: bool = False) -> dict[str, Any]:
    """Counterfactual continuations for the first ``boards`` boards (all rotations); JSON lines, resumable.

    A game whose re-play diverges from its stored replay is written as an error (and retried on resume)
    unless ``allow_divergence``; see ``counterfactual_game``.
    """
    import multiprocessing
    os.environ["PYTHONHASHSEED"] = "0"  # spawned workers replay the Builder exactly, as experiments.run does
    spec = json.loads((directory / "spec.json").read_text())
    _resume_config(output, {"source": str(Path(directory).resolve()), "spec_identity": spec.get("identity"),
                            "rounds": sorted(set(rounds)), "k": k, "allow_divergence": allow_divergence})
    rows = sample_rows(directory, boards)
    done = set()
    if output.exists():
        with output.open() as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" not in item:
                    done.add(item["task_id"])
    tasks = []
    for index, row in enumerate(rows):
        if row["task_id"] in done:
            continue
        with gzip.open(directory / row["replay_file"], "rt") as handle:
            fingerprint = json.load(handle).get("fingerprint")
        tasks.append((spec, row, rounds, k, check and index < check_games, fingerprint, allow_divergence))
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = diverged = unreproduced = 0
    with output.open("a") as handle:
        # Always spawned workers: they start with PYTHONHASHSEED=0 whatever the caller's hash seed is.
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for result in pool.imap_unordered(_worker, tasks):
                errors += "error" in result
                diverged += bool(result.get("diverged"))
                unreproduced += "live" in result and not result["live"]["reproduced"]
                handle.write(json.dumps(result) + "\n"); handle.flush()
    return {"directory": str(directory), "output": str(output), "games": len(rows), "ran": len(tasks),
            "errors": errors, "diverged": diverged, "kept_unreproduced": unreproduced}


# ---------------------------------------------------------------------------
# Analysis: Rao-Blackwellised win rate, outcome decomposition, per-board odds
# ---------------------------------------------------------------------------

def read_results(paths: list[Path]) -> list[dict[str, Any]]:
    stems = [Path(p).stem for p in paths]
    if len(set(stems)) != len(stems):  # the stem labels the run: board clusters and luck keys
        raise ValueError(f"pooled result files must have distinct names, got {stems}")
    out = []
    for path in paths:
        with Path(path).open() as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    item["run"] = Path(path).stem
                    out.append(item)
    return out


def _snapshot_values(game: dict[str, Any], seat: int, rounds: list[int]) -> dict[int, dict[str, float]]:
    """Per snapshot round: estimated P(win) from continuations, its MC noise variance and K.

    A game that ended before round t has no snapshot there: its outcome was already decided (V_t = W).
    """
    win = float(game["live"]["winner"] == seat)
    by_round = {s["round"]: s for s in game["snapshots"]}
    values = {}
    for t in rounds:
        snap = by_round.get(t)
        if snap is None or not snap["continuations"]:
            values[t] = {"v": win, "noise": 0.0, "k": 0}
            continue
        wins = [float(c["winner"] == seat) for c in snap["continuations"]]
        k = len(wins)
        v = sum(wins) / k
        values[t] = {"v": v, "noise": v * (1 - v) / (k - 1) if k > 1 else 0.0, "k": k}
    return values


def summarize(results: list[dict[str, Any]], *, arm: str, control: str,
              luck_by_task: dict[str, dict[str, Any]] | None = None,
              include_unreproduced: bool = False) -> dict[str, Any]:
    """Counterfactual summary of ``read_results`` output; ``luck_by_task`` is keyed ``"<run>|<task_id>"``
    (run = the results file's stem).

    Games whose re-play did not reproduce the stored game are left out unless ``include_unreproduced``;
    when included they count as fresh games of the same policies, and are never joined to stored luck.
    """
    import numpy as np
    from .luck import board_bootstrap
    finished = [g for g in results if "error" not in g and g["live"]["winner"] is not None]
    games = [g for g in finished if include_unreproduced or g["live"].get("reproduced", False)]
    rounds = sorted({s["round"] for g in games for s in g["snapshots"]})
    match = lambda name, wanted: name == wanted or name.split(":")[-1] == wanted
    records = []
    for g in games:
        n = len(g["seats"])
        for seat, policy in enumerate(g["seats"]):
            group = "arm" if match(policy, arm) else "control" if match(policy, control) else None
            values = _snapshot_values(g, seat, rounds)
            records.append({"board": f"{g['run']}|{g['board_index']}", "group": group, "seat": seat, "n": n,
                            "task_id": g["task_id"], "key": f"{g['run']}|{g['task_id']}", "win": float(g["live"]["winner"] == seat), "values": values,
                            "rounds_played": g["live"]["rounds_played"],
                            "reproduced": bool(g["live"].get("reproduced", False))})
    grouped = [r for r in records if r["group"] is not None]
    out: dict[str, Any] = {"games": len(games), "errors": sum("error" in g for g in results), "rounds": rounds,
                           "excluded_unreproduced": len(finished) - len(games),
                           "reproduced": sum(g["live"].get("reproduced", False) for g in games),
                           "exact_replay_checks": [s["exact_replay"] for g in games for s in g["snapshots"]
                                                   if "exact_replay" in s],
                           "continuations_truncated": sum(c["truncated"] for g in games for s in g["snapshots"]
                                                          for c in s["continuations"])}
    if not grouped:
        return out  # nothing left to analyse (e.g. every game excluded as unreproduced)
    # (a) Rao-Blackwellised win rate: P(win | after setup) instead of the 0/1 result, same games.
    values = {"raw": [r["win"] for r in grouped]}
    for t in rounds:
        values[f"v{t}"] = [r["values"][t]["v"] for r in grouped]
    boot = board_bootstrap(grouped, values)
    out["strength"] = {name: {key: boot[name][key] for key in ("arm", "control", "diff", "ci", "se")}
                       for name in values}
    raw_se = boot["raw"]["se"]
    for t in rounds:
        out["strength"][f"v{t}"]["ess_multiplier"] = (raw_se / boot[f"v{t}"]["se"]) ** 2 if boot[f"v{t}"]["se"] else None
    out["strength"]["meta"] = boot["_meta"]
    # (b) Decomposition over every seat-game: Var(W) = Var(V_t) + E[V_t (1 - V_t)] (martingale).
    win = np.array([r["win"] for r in records])
    total = win.var()
    decomposition = []
    for t in rounds:
        v = np.array([r["values"][t]["v"] for r in records])
        noise = np.array([r["values"][t]["noise"] for r in records])
        explained = max(0.0, v.var() - noise.mean())
        winners = win == 1
        decomposition.append({
            "round": t, "games_still_running": int(sum(r["values"][t]["k"] > 0 for r in records) / max(1, records[0]["n"])),
            "share_decided": explained / total,  # outcome variance already fixed by the state at round t
            "share_open": 1 - explained / total,  # still decided by later dice (and play under them)
            "winner_mean_p": float(v[winners].mean()), "loser_mean_p": float(v[~winners].mean()),
        })
    out["decomposition"] = decomposition
    # Luck vs everything else inside each interval: regress the change in P(win) on that interval's
    # measured luck (own minus opponents' mean, card and VP units).
    if luck_by_task:
        steps = list(zip(rounds, rounds[1:] + [None]))
        intervals = []
        for t1, t2 in steps:
            dv, xs, noise = [], [], []
            for r in records:
                luck = luck_by_task.get(r["key"]) if r["reproduced"] else None
                if not luck or "error" in luck:
                    continue
                n, s = r["n"], r["seat"]
                end = r["win"] if t2 is None else r["values"][t2]["v"]
                start = r["values"][t1]["v"]
                lo, hi = t1, (t2 if t2 is not None else 10 ** 6)
                feats = []
                for key in ("rounds", "rounds_vp"):
                    tot = [sum(row[i] for row in luck[key][lo:hi]) for i in range(n)]
                    feats.append(tot[s] - (sum(tot) - tot[s]) / (n - 1))
                dv.append(end - start)
                xs.append(feats)
                noise.append(r["values"][t1]["noise"] + (0.0 if t2 is None else r["values"][t2]["noise"]))
            dv, xs = np.array(dv), np.array(xs)
            if len(dv) < 10 or dv.var() == 0:
                continue
            design = np.column_stack([np.ones(len(dv)), xs])
            coef = np.linalg.lstsq(design, dv, rcond=None)[0]
            r2 = 1 - (dv - design @ coef).var() / dv.var()
            # Continuation noise of both ends inflates Var(dV); it is independent of the realised luck,
            # so the luck-explained part is unbiased and only the denominator needs the correction.
            # No positive variance left after the noise correction: the corrected R² is undefined.
            true_var = dv.var() - float(np.mean(noise))
            intervals.append({"from": t1, "to": "end" if t2 is None else t2, "var_change": float(dv.var()),
                              "share_of_outcome_var": float(dv.var() / total), "luck_r2": float(r2),
                              "share_of_outcome_var_corrected": float(max(true_var, 0.0) / total),
                              "luck_r2_corrected": (float(min(1.0, r2 * dv.var() / true_var))
                                                    if true_var > 0 else None),
                              "per_card": float(coef[1])})
        out["intervals"] = intervals
    # (c) Per board: P(an arm seat wins | board, seating, after setup) over dice, rotations averaged.
    first = rounds[0] if rounds else None
    if first is not None:
        per_board: dict[str, list[float]] = {}
        noise_board: dict[str, list[float]] = {}
        for g in games:
            snap = next((s for s in g["snapshots"] if s["round"] == first), None)
            if snap is None or not snap["continuations"]:
                continue
            arm_seats = {s for s, p in enumerate(g["seats"]) if match(p, arm)}
            ctl_seats = {s for s, p in enumerate(g["seats"]) if match(p, control)}
            k = len(snap["continuations"])
            pa = sum(c["winner"] in arm_seats for c in snap["continuations"]) / k
            pc = sum(c["winner"] in ctl_seats for c in snap["continuations"]) / k
            key = f"{g['run']}|{g['board_index']}"
            per_board.setdefault(key, []).append(pa - pc)
            noise_board.setdefault(key, []).append(((pa + pc) - (pa - pc) ** 2) / max(1, k - 1))
        edges = np.array([np.mean(v) for v in per_board.values()])
        noise = np.array([np.sum(noise_board[k_]) / len(noise_board[k_]) ** 2 for k_ in per_board])
        arm_share = len([p for p in games[0]["seats"] if match(p, arm)]) / len(games[0]["seats"])
        out["per_board"] = {
            "boards": len(edges), "mean_edge": float(edges.mean()),
            "sd_edge": float(edges.std()), "sd_from_dice_noise": float(np.sqrt(noise.mean())),
            "sd_true_estimate": float(np.sqrt(max(0.0, edges.var() - noise.mean()))),
            "share_boards_arm_favoured": float((edges > 0).mean()),
            "quantiles": {q: float(np.quantile(edges, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "arm_seat_share": arm_share,
            "note": "edge = P(an arm seat wins) - P(a control seat wins) over fresh dice from the after-setup "
                    "state, averaged over the board's rotations",
        }
    return out
