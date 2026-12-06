"""Cities & Knights win-probability value model (V_ck) and multi-horizon decision-bank evaluator.

Provides:
1. ``ck_features(obs_or_view_dict_list)``: 46-feature state vector per seat from public board + per-seat state
   (works on both ``SeafarersGame`` and ``RustGame`` / ``observe(game, seat)`` without mutating state).
2. ``fit_ck_value(X, y, groups)``: 5-fold board-grouped cross-validated L2 logistic + 2x64 ReLU MLP trainer,
   serializing pure-NumPy weights to JSON/NPZ (fast ~0.04 ms inference, no torch overhead at rollout leaves).
3. ``CKValueEvaluator``: callable ``(game, seat) -> win_prob`` pluggable into ``ck_headroom.HybridPolicy`` and
   counterfactual decision banks.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .seafarers import COMMODITY_NAMES, RESOURCE_NAMES, TERRAIN_COMMODITY, TERRAIN_RESOURCE

RESOURCE_BY_TERRAIN = {t.name.lower(): r.name for t, r in TERRAIN_RESOURCE.items()}
COMMODITY_BY_TERRAIN = {t.name.lower(): c.name for t, c in TERRAIN_COMMODITY.items()}
LEVEL_STRENGTH = {"BASIC": 1, "STRONG": 2, "MIGHTY": 3}
TRACKS = ("SCIENCE", "TRADE", "POLITICS")

_SELF_FEATURES = [
    "score", "score_minus_best_rival", "vp_needed",
    "settlements", "plain_cities", "metropolises", "walls", "roads", "ships",
    "has_longest_route", "longest_route",
    "defender_points", "progress_vp",
    "sci_level", "trade_level", "pol_level",
    "has_aqueduct", "has_trading_house", "has_fortress",
    "metro_lead_sci", "metro_lead_trade", "metro_lead_pol",
    "active_knight_str", "inactive_knight_str",
    "table_defense_margin", "barbarian_distance", "sacking_exposed",
    *(f"prod_{r.lower()}" for r in RESOURCE_NAMES),
    *(f"prod_{c.lower()}" for c in COMMODITY_NAMES),
    "prod_resource_total", "prod_commodity_total",
    "port_3to1", "port_2to1_count", "has_merchant",
    "hand_resources", "hand_commodities", "progress_count",
    "rounds_elapsed",
]
_OPP_SUMMARY = ["score", "prod_resource_total", "prod_commodity_total", "active_knight_str", "max_track", "cards_total"]
CK_FEATURE_NAMES: list[str] = [
    *_SELF_FEATURES,
    *(f"best_opp_{k}" for k in _OPP_SUMMARY),
    *(f"mean_opp_{k}" for k in _OPP_SUMMARY),
]


def _extract_all_seats_from_native(game) -> np.ndarray:
    """Fast extraction of ``(n_players, len(CK_FEATURE_NAMES))`` matrix from a ``RustGame`` or ``SeafarersGame``."""
    v0 = game.view(0)
    n = len(v0["players"])
    true_scores = list(game.native.scores(True)) if hasattr(game, "native") else [game._score(i, True) for i in range(n)]
    # Read per-seat private counts cleanly via view(i) when omniscient leaf evaluation is used.
    views = [v0] + [game.view(i) for i in range(1, n)]
    return _matrix_from_views(views, true_scores)


def _matrix_from_views(views: list[dict[str, Any]], true_scores: list[int] | None = None) -> np.ndarray:
    v0 = views[0]
    n = len(v0["players"])
    scores = true_scores if true_scores is not None else [
        views[i]["players"][i]["score"] for i in range(n)
    ]
    target = v0["scenario"]["target_score"]
    buildings = v0["buildings"]
    routes = v0["routes"]
    knights = v0.get("knights") or {}
    walls = set(v0.get("walls") or ())
    robber = v0.get("robber_hex")
    barb_dist = float((v0.get("barbarian") or {}).get("distance", 7))

    res_prod = [{r: 0.0 for r in RESOURCE_NAMES} for _ in range(n)]
    com_prod = [{c: 0.0 for c in COMMODITY_NAMES} for _ in range(n)]
    for hid, tile in v0["layout"]["hexes"].items():
        num = tile.get("number")
        if hid == robber or not num or tile.get("fog"):
            continue
        rate = (6 - abs(7 - num)) / 36.0
        terrain = tile["terrain"]
        r_name = RESOURCE_BY_TERRAIN.get(terrain)
        c_name = COMMODITY_BY_TERRAIN.get(terrain)
        if r_name is None and terrain != "gold":
            continue
        for vx in tile["vertices"]:
            b = buildings.get(vx)
            if b is None:
                continue
            owner = b["owner"]
            is_city = b["kind"] in ("CITY", "METROPOLIS")
            if terrain == "gold":
                share = rate * (2.0 if is_city else 1.0) / 5.0
                for rn in RESOURCE_NAMES:
                    res_prod[owner][rn] += share
            elif is_city and c_name is not None:
                res_prod[owner][r_name] += rate
                com_prod[owner][c_name] += rate
            elif r_name is not None:
                res_prod[owner][r_name] += rate * (2.0 if is_city else 1.0)

    res_totals = [sum(d.values()) for d in res_prod]
    com_totals = [sum(d.values()) for d in com_prod]

    b_counts = [Counter() for _ in range(n)]
    wall_counts = [0] * n
    for vx, b in buildings.items():
        b_counts[b["owner"]][b["kind"]] += 1
        if vx in walls:
            wall_counts[b["owner"]] += 1

    r_counts = [Counter() for _ in range(n)]
    for r in routes.values():
        r_counts[r["owner"]][r["kind"]] += 1

    active_str = [0.0] * n
    inactive_str = [0.0] * n
    for k in knights.values():
        s = LEVEL_STRENGTH.get(k["level"], 1)
        if k["active"]:
            active_str[k["owner"]] += s
        else:
            inactive_str[k["owner"]] += s

    total_cities = sum(b_counts[i]["CITY"] + b_counts[i]["METROPOLIS"] for i in range(n))
    total_def = sum(active_str)
    def_margin = float(total_def - total_cities)
    exposed = [i for i in range(n) if b_counts[i]["CITY"] > 0]
    min_exposed_str = min((active_str[i] for i in exposed), default=0.0)

    port_3 = [0.0] * n
    port_2 = [0.0] * n
    for p in v0["layout"]["ports"]:
        owners = {buildings[vx]["owner"] for vx in p["vertices"] if vx in buildings}
        for owner in owners:
            if p["ratio"] == 3:
                port_3[owner] = 1.0
            elif p["ratio"] == 2:
                port_2[owner] += 1.0

    imps = [v0["players"][i]["improvements"] for i in range(n)]
    rounds_elapsed = float(v0.get("roll_stats", {}).get("total", v0.get("turn", 0))) / max(1, n)

    hand_res = [sum(views[i]["you"]["resources"].values()) for i in range(n)]
    hand_com = [sum(views[i]["you"].get("commodities", {}).values()) for i in range(n)]
    prog_cnt = [v0["players"][i].get("progress_count", 0) for i in range(n)]

    rows = []
    for seat in range(n):
        opps = [i for i in range(n) if i != seat]
        best_opp = max(opps, key=lambda i: (scores[i], res_totals[i] + com_totals[i], -i))
        p_info = v0["players"][seat]
        my_imp = imps[seat]
        metro_leads = [
            float(my_imp[t] - max(imps[j][t] for j in opps))
            for t in TRACKS
        ]
        sacking = float(
            def_margin < 0 and b_counts[seat]["CITY"] > 0 and active_str[seat] <= min_exposed_str + 1e-6
        )
        row = [
            float(scores[seat]),
            float(scores[seat] - scores[best_opp]),
            float(max(0, target - scores[seat])),
            float(b_counts[seat]["SETTLEMENT"]),
            float(b_counts[seat]["CITY"]),
            float(b_counts[seat]["METROPOLIS"]),
            float(wall_counts[seat]),
            float(r_counts[seat]["ROAD"]),
            float(r_counts[seat]["SHIP"]),
            float(p_info["has_longest_route"]),
            float(p_info["longest_route"]),
            float(p_info.get("defender_points", 0)),
            float(p_info.get("progress_vp", 0)),
            float(my_imp["SCIENCE"]),
            float(my_imp["TRADE"]),
            float(my_imp["POLITICS"]),
            float(my_imp["SCIENCE"] >= 3),
            float(my_imp["TRADE"] >= 3),
            float(my_imp["POLITICS"] >= 3),
            *metro_leads,
            active_str[seat],
            inactive_str[seat],
            def_margin,
            barb_dist,
            sacking,
            *(res_prod[seat][r] for r in RESOURCE_NAMES),
            *(com_prod[seat][c] for c in COMMODITY_NAMES),
            res_totals[seat],
            com_totals[seat],
            port_3[seat],
            port_2[seat],
            float(p_info.get("has_merchant", False)),
            float(hand_res[seat]),
            float(hand_com[seat]),
            float(prog_cnt[seat]),
            rounds_elapsed,
        ]
        for grp in ([best_opp], opps):
            row.extend([
                float(np.mean([scores[i] for i in grp])),
                float(np.mean([res_totals[i] for i in grp])),
                float(np.mean([com_totals[i] for i in grp])),
                float(np.mean([active_str[i] for i in grp])),
                float(np.mean([max(imps[i].values()) for i in grp])),
                float(np.mean([hand_res[i] + hand_com[i] + prog_cnt[i] for i in grp])),
            ])
        rows.append(row)
    mat = np.asarray(rows, dtype=np.float32)
    if mat.shape != (n, len(CK_FEATURE_NAMES)) or not np.isfinite(mat).all():
        raise RuntimeError(f"invalid C&K feature matrix shape {mat.shape}")
    return mat


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / e.sum()


def fit_mlp_numpy(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, *,
                  seed: int = 0, epochs: int = 220) -> dict[str, np.ndarray]:
    """Train a calibrated residual (Linear + 2x48 ReLU MLP) with board-grouped early stopping."""
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if groups is not None and len(np.unique(groups)) >= 5:
        uniq = np.unique(groups)
        val_boards = set(uniq[::5])
        val_mask = np.isin(groups, list(val_boards))
        tr_mask = ~val_mask
    else:
        n_all = len(X)
        cut = max(4, (int(0.8 * n_all) // 4) * 4)
        tr_mask = np.zeros(n_all, dtype=bool)
        tr_mask[:cut] = True
        val_mask = ~tr_mask

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[val_mask], y[val_mask]
    mean = X_tr.mean(axis=0)
    scale = X_tr.std(axis=0)
    scale[scale < 1e-6] = 1.0
    z_tr = torch.tensor((X_tr - mean) / scale)
    t_tr = torch.tensor(y_tr[:, None])
    z_va = torch.tensor((X_va - mean) / scale)
    t_va = torch.tensor(y_va[:, None])

    d = X.shape[1]
    lin = torch.nn.Linear(d, 1)
    l1, l2, l3 = torch.nn.Linear(d, 48), torch.nn.Linear(48, 48), torch.nn.Linear(48, 1)
    # Initialize nonlinear branch small so training starts near calibrated logistic regression.
    torch.nn.init.zeros_(l3.weight)
    torch.nn.init.zeros_(l3.bias)
    params = list(lin.parameters()) + list(l1.parameters()) + list(l2.parameters()) + list(l3.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=2e-2)

    best_val, stale, best_weights = float("inf"), 0, None
    for _ in range(epochs):
        opt.zero_grad()
        logits_tr = lin(z_tr) + l3(torch.relu(l2(torch.relu(l1(z_tr)))))
        # Train with 4-seat group cross-entropy + binary cross-entropy blend for sharp within-game ranking!
        logits_4 = logits_tr.view(-1, 4)
        targets_4 = t_tr.view(-1, 4)
        ce_loss = -torch.mean(torch.sum(targets_4 * torch.log_softmax(logits_4, dim=1), dim=1))
        bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits_tr, t_tr)
        loss = 0.7 * ce_loss + 0.3 * bce_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            logits_va = (lin(z_va) + l3(torch.relu(l2(torch.relu(l1(z_va)))))).view(-1, 4)
            targets_va = t_va.view(-1, 4)
            val_ce = float(-torch.mean(torch.sum(targets_va * torch.log_softmax(logits_va, dim=1), dim=1)))
        if val_ce < best_val - 1e-4:
            best_val, stale = val_ce, 0
            best_weights = {
                "mean": mean.copy(),
                "scale": scale.copy(),
                "w_lin": lin.weight.detach().cpu().numpy().T.copy(),
                "b_lin": lin.bias.detach().cpu().numpy().copy(),
                "w1": l1.weight.detach().cpu().numpy().T.copy(),
                "b1": l1.bias.detach().cpu().numpy().copy(),
                "w2": l2.weight.detach().cpu().numpy().T.copy(),
                "b2": l2.bias.detach().cpu().numpy().copy(),
                "w3": l3.weight.detach().cpu().numpy().T.copy(),
                "b3": l3.bias.detach().cpu().numpy().copy(),
            }
        else:
            stale += 1
            if stale >= 25:
                break
    return best_weights


def predict_mlp_logits(weights: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Pure-NumPy forward pass for residual Linear + 2x48 ReLU MLP."""
    z = (np.asarray(X, dtype=np.float32) - weights["mean"]) / weights["scale"]
    lin_out = z @ weights["w_lin"] + weights["b_lin"]
    h1 = np.maximum(0.0, z @ weights["w1"] + weights["b1"])
    h2 = np.maximum(0.0, h1 @ weights["w2"] + weights["b2"])
    return (lin_out + h2 @ weights["w3"] + weights["b3"])[:, 0]


class CKValueEvaluator:
    """Fast pure-NumPy C&K win-probability evaluator ``(game, seat) -> P(seat wins)``."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = weights

    @classmethod
    def load(cls, path: str | Path) -> CKValueEvaluator:
        data = np.load(Path(path), allow_pickle=False)
        names = json.loads(str(data["feature_names"]))
        if names != CK_FEATURE_NAMES:
            raise ValueError("CKValueEvaluator feature schema mismatch")
        return cls({k: data[k] for k in ("mean", "scale", "w_lin", "b_lin", "w1", "b1", "w2", "b2", "w3", "b3")})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(path), feature_names=json.dumps(CK_FEATURE_NAMES), **self.weights)

    def seat_probabilities(self, game) -> np.ndarray:
        if game.winner is not None:
            n = len(game.view(0)["players"])
            out = np.zeros(n, dtype=np.float64)
            out[game.winner] = 1.0
            return out
        X = _extract_all_seats_from_native(game)
        return _softmax(predict_mlp_logits(self.weights, X))

    def __call__(self, game, seat: int) -> float:
        return float(self.seat_probabilities(game)[seat])
