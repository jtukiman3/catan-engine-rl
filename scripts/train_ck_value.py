"""Generate diverse C&K trajectories on Rust, evaluate 5-fold OOF V_ck models, and save ck-value-mlp-v1.npz."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np

from catan_engine import headless
from catan_engine.builder_models import ck_room_builder_full, ck_room_mcts
from catan_engine.ck_value import (
    CK_FEATURE_NAMES, CKValueEvaluator, _extract_all_seats_from_native,
    _softmax, fit_mlp_numpy, predict_mlp_logits,
)
from catan_engine.sparring import ck_expander, ck_knight_punisher, ck_metro_rusher
from catan_engine.trade_bank_value import _logistic_logits, fit_logistic

LINEUPS = [
    ("full_self", [ck_room_builder_full] * 4),
    ("sparring_mix1", [ck_room_builder_full, ck_metro_rusher, ck_knight_punisher, ck_expander]),
    ("sparring_mix2", [ck_room_builder_full, ck_room_mcts, ck_metro_rusher, ck_knight_punisher]),
]


def _play_one(args: tuple[int, int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    board_idx, rot, seed_base = args
    board_seed = seed_base + board_idx
    game_seed = seed_base * 31 + board_idx * 7 + rot
    _, factories = LINEUPS[(board_idx + rot) % len(LINEUPS)]
    rotated = factories[rot:] + factories[:rot]
    env = headless.make_env("base", 4, cities_knights=True, domestic_trade=False,
                            backend="rust", board_seed=board_seed, max_steps=4000)
    obs = env.reset(seed=game_seed)
    policies = [f(game_seed * 13 + s) for s, f in enumerate(rotated)]
    for p in policies:
        if hasattr(p, "bind_env"):
            p.bind_env(env)
    snapshots = []
    last_round = -1
    while env.actor is not None and not env.truncated:
        actor = env.actor
        v = obs["view"]
        turn_round = v.get("turn", 0) // 4
        if v["phase"] == "roll" and turn_round > last_round and turn_round >= 1:
            last_round = turn_round
            snapshots.append(_extract_all_seats_from_native(env.game))
        obs = env.step(actor, policies[actor].choose_action(obs))["observation"]
    winner = env.game.winner
    if winner is None or not snapshots:
        return board_idx, np.empty((0, len(CK_FEATURE_NAMES)), np.float32), np.empty((0,), np.float32)
    X = np.concatenate(snapshots, axis=0)
    y_one = np.zeros(4, dtype=np.float32)
    y_one[winner] = 1.0
    y = np.tile(y_one, len(snapshots))
    return board_idx, X, y


def _eval_probs(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    return logloss, brier


def main() -> None:
    t0 = time.perf_counter()
    n_boards = 70  # 70 boards x 4 rotations = 280 diverse 4p C&K games (~45k seat-round rows)
    seed_base = 2026120401
    tasks = [(b, r, seed_base) for b in range(n_boards) for r in range(4)]
    boards_list, X_list, y_list = [], [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for b, X, y in pool.map(_play_one, tasks):
            if len(X):
                boards_list.append(np.full(len(X), b, dtype=np.int32))
                X_list.append(X)
                y_list.append(y)
    groups = np.concatenate(boards_list)
    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    n_snaps = len(X_all) // 4

    # 5-fold board-grouped out-of-fold validation
    oof_vp = np.zeros(len(y_all), dtype=np.float64)
    oof_log = np.zeros(len(y_all), dtype=np.float64)
    oof_mlp = np.zeros(len(y_all), dtype=np.float64)

    # VP share baseline (softmax of score * 0.5)
    for s in range(n_snaps):
        sl = slice(4 * s, 4 * s + 4)
        scores = X_all[sl, 0]
        total_s = np.sum(np.maximum(scores, 0.1))
        oof_vp[sl] = np.maximum(scores, 0.1) / total_s

    for fold in range(5):
        val_mask = (groups % 5) == fold
        tr_mask = ~val_mask
        log_m = fit_logistic(X_all[tr_mask], y_all[tr_mask], l2=2.0)
        mlp_m = fit_mlp_numpy(X_all[tr_mask], y_all[tr_mask], groups[tr_mask], seed=fold + 10, epochs=220)

        val_indices = np.where(val_mask)[0]
        log_raw = _logistic_logits(log_m, X_all[val_mask])
        mlp_raw = predict_mlp_logits(mlp_m, X_all[val_mask])
        for k in range(0, len(val_indices), 4):
            idx4 = val_indices[k:k + 4]
            oof_log[idx4] = _softmax(log_raw[k:k + 4])
            oof_mlp[idx4] = _softmax(mlp_raw[k:k + 4])

    vp_ll, vp_br = _eval_probs(oof_vp, y_all)
    lg_ll, lg_br = _eval_probs(oof_log, y_all)
    ml_ll, ml_br = _eval_probs(oof_mlp, y_all)

    full_mlp = fit_mlp_numpy(X_all, y_all, groups, seed=42, epochs=220)
    out_model = Path("src/catan_engine/models/ck-value-mlp-v1.npz")
    CKValueEvaluator(full_mlp).save(out_model)

    summary = {
        "games_requested": len(tasks),
        "snapshots": n_snaps,
        "seat_rows": int(len(y_all)),
        "seconds": round(time.perf_counter() - t0, 2),
        "oof_5fold": {
            "vp_share": {"log_loss": round(vp_ll, 4), "brier": round(vp_br, 4)},
            "logistic": {"log_loss": round(lg_ll, 4), "brier": round(lg_br, 4)},
            "mlp_2x64": {"log_loss": round(ml_ll, 4), "brier": round(ml_br, 4)},
        },
        "model_path": str(out_model),
    }
    report_path = Path("work/ck_value_v1_metrics.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
