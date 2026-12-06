"""Counterfactual C&K Decision Bank evaluated with H-round determinized rollouts + V_ck MLP surrogate.

Why: Full 4-player C&K games have binomial SE = 2.50pp at 400 games, requiring ~1,200+ games to resolve
+2pp tactical improvements, and rare progress-card / metropolis / barbarian choices only occur in a subset
of games. Mining contested C&K decision points and scoring policy choices via paired common-dice H=6 round
rollouts evaluated by our calibrated ``CKValueEvaluator`` (OOF log-loss 0.4188) resolves per-decision ΔW_self
with ~4x lower variance per CPU-minute before running full-game multi-ecology confirmations.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable

import numpy as np

from . import headless
from .ck_headroom import _native, choice_reveals, determinized_state, live_state, observe, signature
from .ck_value import CKValueEvaluator
from .rust_backend import RustGame


def mine_ck_points(
    reference_factory: Callable[[int], Any],
    probe_factories: list[Callable[[int], Any]],
    *,
    boards: int = 30,
    seed_base: int = 2026120450,
    max_per_game: int = 8,
) -> list[dict[str, Any]]:
    """Collect live C&K decision points where at least two candidate policies disagree."""
    points: list[dict[str, Any]] = []
    for b in range(boards):
        board_seed = seed_base + b
        game_seed = seed_base * 17 + b
        env = headless.make_env("base", 4, cities_knights=True, domestic_trade=False,
                                backend="rust", board_seed=board_seed, max_steps=3500)
        obs = env.reset(seed=game_seed)
        ref_bots = [reference_factory(game_seed * 11 + s) for s in range(4)]
        probes = [[pf(game_seed * 11 + s) for s in range(4)] for pf in probe_factories]
        taken = 0
        rng = random.Random(game_seed ^ 0x55AA)
        while env.actor is not None and not env.truncated:
            actor = env.actor
            v = obs["view"]
            if len(obs["action_templates"]) >= 2 and not v["phase"].startswith("setup_"):
                a_ref = ref_bots[actor].choose_action(obs)
                alts = {signature(a_ref): a_ref}
                for pb in probes:
                    a_p = pb[actor].choose_action(obs)
                    alts[signature(a_p)] = a_p
                if len(alts) >= 2 and taken < max_per_game and rng.random() < 0.45:
                    points.append({
                        "board": b,
                        "turn": v.get("turn", 0),
                        "phase": v["phase"],
                        "seat": actor,
                        "state": live_state(env.game),
                        "obs": json.loads(json.dumps(obs)),
                        "ref_action": a_ref,
                        "alternatives": list(alts.values()),
                    })
                    taken += 1
                    obs = env.step(actor, a_ref)["observation"]
                    continue
            obs = env.step(actor, ref_bots[actor].choose_action(obs))["observation"]
    return points


def evaluate_policies_on_bank(
    points: list[dict[str, Any]],
    named_factories: dict[str, Callable[[int], Any]],
    rollout_factory: Callable[[int], Any],
    evaluator: CKValueEvaluator,
    *,
    determinizations: int = 8,
    horizon_rounds: int = 7,
) -> dict[str, Any]:
    """Paired common-random-number counterfactual evaluation of policies over ``points``."""
    branch_deltas: dict[int, dict[str, list[float]]] = {}
    rollout_bot = rollout_factory(99991)

    for idx, pt in enumerate(points):
        seat = pt["seat"]
        obs = pt["obs"]
        state = json.loads(pt["state"])
        keep_hand, keep_progress = choice_reveals(state, seat)
        # Map each policy name to its chosen action at this point
        chosen_by_policy = {}
        unique_actions = {}
        for name, fac in named_factories.items():
            bot = fac(1000 + idx * 7 + seat)
            act = bot.choose_action(obs)
            sig = signature(act)
            chosen_by_policy[name] = sig
            unique_actions[sig] = act

        sig_scores: dict[str, list[float]] = {sig: [] for sig in unique_actions}
        rng = random.Random(int.from_bytes(hashlib.sha256(f"ck-bank|{idx}".encode()).digest()[:8], "big"))
        for k in range(determinizations):
            det_state = determinized_state(state, seat, rng, keep_hand, keep_progress)
            root = _native(det_state)
            p_seed = rng.randrange(2 ** 31)
            for sig, act in unique_actions.items():
                child = object.__new__(RustGame)
                child.native = root.native.duplicate()
                child._status = child.native.status()
                rollout_bot.rng.seed(p_seed)
                n_seats = 4
                start_turn = child.turn
                try:
                    child.act(seat, act)
                except Exception:
                    continue
                steps = 0
                while child.winner is None and steps < 500:
                    if child.turn >= start_turn + horizon_rounds * n_seats and child.phase == "roll":
                        break
                    actor = child.acting_players[0]
                    legal = child._legal_actions(actor)
                    if len(legal) == 1 and "count" not in legal[0]:
                        child.act(actor, legal[0])
                    else:
                        child.act(actor, rollout_bot.choose_action(observe(child, actor)))
                    steps += 1
                sig_scores[sig].append(evaluator(child, seat))
        pt["chosen_by_policy"] = chosen_by_policy
        branch_deltas[idx] = sig_scores

    names = list(named_factories)
    ref_name = names[0]
    results = {}
    boards = sorted({pt["board"] for pt in points})
    boot_rng = random.Random(20261204)
    draws = [Counter(boot_rng.choices(boards, k=len(boards))) for _ in range(2000)] if len(boards) >= 2 else []

    for name in names[1:]:
        per_point = []
        disagreed = []
        by_board: dict[int, list[float]] = {b: [] for b in boards}
        for idx, pt in enumerate(points):
            s_cand = pt["chosen_by_policy"][name]
            s_ref = pt["chosen_by_policy"][ref_name]
            vals_c = branch_deltas[idx].get(s_cand, [])
            vals_r = branch_deltas[idx].get(s_ref, [])
            if not vals_c or not vals_r:
                continue
            diff = float(np.mean(vals_c) - np.mean(vals_r))
            per_point.append(diff)
            by_board[pt["board"]].append(diff)
            if s_cand != s_ref:
                disagreed.append(diff)
        ci = None
        if draws and per_point:
            samples = []
            for d in draws:
                num = sum(sum(by_board[b]) * k for b, k in d.items())
                den = sum(len(by_board[b]) * k for b, k in d.items())
                if den:
                    samples.append(num / den)
            samples.sort()
            ci = [round(samples[int(0.025 * len(samples))], 5), round(samples[int(0.975 * len(samples))], 5)]
        results[f"{name} - {ref_name}"] = {
            "points": len(per_point),
            "disagreements": len(disagreed),
            "mean_delta_win_prob": round(float(np.mean(per_point)), 5) if per_point else 0.0,
            "mean_delta_on_disagreements": round(float(np.mean(disagreed)), 5) if disagreed else 0.0,
            "board_bootstrap95": ci,
        }
    return {"points_total": len(points), "boards": len(boards), "contrasts": results}
