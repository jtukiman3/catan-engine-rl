"""Pure-NumPy 2-layer win-probability MLP for Base and Seafarers (3p and 4p).

Strictly uses player-visible public state plus the acting seat's own private
information (own hand, own development cards). Never reads opponent hands,
hidden development deck order, or undiscovered fog tiles.
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .model import BuildingKind
from .seafarers import RESOURCE_NAMES

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "is_3p",
    "my_vp_frac",
    "vp_lead_best",
    "vp_lead_mean",
    "dist_to_win",
    "table_progress",
    "my_income",
    "income_lead_best",
    "income_variety",
    "port_gain",
    "own_cities",
    "own_settlements",
    "route_len",
    "route_margin",
    "has_longest_route",
    "played_knights",
    "held_knights",
    "army_margin",
    "has_largest_army",
    "vp_cards",
    "hand_size",
    "reachable_sites",
    "island_points",
    "trailing_x_coiled",
    "leading_x_fragile_award",
    "saturated_x_ows_income",
)

_TERRAIN_TO_RES: dict[str, str] = {
    "hills": "BRICK",
    "forest": "LUMBER",
    "pasture": "WOOL",
    "fields": "GRAIN",
    "mountains": "ORE",
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _assemble_features(
    *,
    players: int,
    target: float,
    my_vp: float,
    rival_vps: list[float],
    my_income: float,
    max_rival_income: float,
    own_res_income: dict[str, float],
    port_gain: float,
    own_cities: int,
    own_settlements: int,
    own_longest_route: int,
    max_rival_route: int,
    has_longest_route: bool,
    own_played_knights: int,
    own_held_knights: int,
    max_rival_played_knights: int,
    has_largest_army: bool,
    own_vp_cards: int,
    own_hand_total: float,
    open_sites_within_2_edges: int,
    own_island_points: float,
) -> np.ndarray:
    target_safe = max(1.0, float(target))
    max_rival_vp = max(rival_vps) if rival_vps else 0.0
    mean_rival_vp = (sum(rival_vps) / len(rival_vps)) if rival_vps else 0.0
    max_table_vp = max(my_vp, max_rival_vp)

    is_3p = 1.0 if players == 3 else 0.0
    my_vp_frac = my_vp / target_safe
    vp_lead_best = (my_vp - max_rival_vp) / target_safe
    vp_lead_mean = (my_vp - mean_rival_vp) / target_safe
    dist_to_win = max(0.0, target_safe - my_vp) / target_safe
    table_progress = _clamp((max_table_vp - 2.0) / max(1.0, target_safe - 3.0), 0.0, 1.0)

    income_lead_best = my_income - max_rival_income
    income_variety = sum(1.0 for r in RESOURCE_NAMES if own_res_income.get(r, 0.0) > 0.0) / 5.0

    own_cities_f = own_cities / 4.0
    own_settlements_f = own_settlements / 5.0
    route_len = own_longest_route / 10.0
    route_margin = _clamp((own_longest_route - max_rival_route) / 5.0, -1.5, 1.5)
    has_lr_f = 1.0 if has_longest_route else 0.0

    played_knights_f = own_played_knights / 5.0
    held_knights_f = own_held_knights / 3.0
    army_margin = _clamp((own_played_knights - max_rival_played_knights) / 4.0, -1.5, 1.5)
    has_la_f = 1.0 if has_largest_army else 0.0

    vp_cards_f = own_vp_cards / 3.0
    hand_size = min(12.0, float(own_hand_total)) / 10.0
    reachable_sites = min(6, open_sites_within_2_edges) / 6.0
    island_points = float(own_island_points) / 4.0

    trailing_x_coiled = (
        max(0.0, (max_rival_vp - my_vp) / 4.0)
        * _sigmoid_scalar(8.0 * (income_lead_best + 0.20))
    )
    fragile_award = float(
        (has_longest_route and (own_longest_route - max_rival_route) <= 1)
        or (has_largest_army and (own_played_knights - max_rival_played_knights) <= 1)
    )
    leading_x_fragile_award = max(0.0, 1.0 - dist_to_win * 2.5) * fragile_award

    own_ows_income = (
        own_res_income.get("ORE", 0.0)
        + own_res_income.get("GRAIN", 0.0)
        + own_res_income.get("WOOL", 0.0)
    )
    saturated_x_ows_income = (
        (1.0 if (reachable_sites <= 0.17 or own_settlements_f >= 1.0) else 0.0)
        * own_ows_income
    )

    return np.array(
        (
            is_3p,
            my_vp_frac,
            vp_lead_best,
            vp_lead_mean,
            dist_to_win,
            table_progress,
            my_income,
            income_lead_best,
            income_variety,
            port_gain,
            own_cities_f,
            own_settlements_f,
            route_len,
            route_margin,
            has_lr_f,
            played_knights_f,
            held_knights_f,
            army_margin,
            has_la_f,
            vp_cards_f,
            hand_size,
            reachable_sites,
            island_points,
            trailing_x_coiled,
            leading_x_fragile_award,
            saturated_x_ows_income,
        ),
        dtype=np.float32,
    )


def _reachable_open_sites_from_view(view: dict[str, Any], seat: int) -> int:
    """Count open land settlement sites within 2 edges of own network."""
    layout = view["layout"]
    hexes = layout["hexes"]
    edges = layout["edges"]
    buildings = view["buildings"]
    routes = view["routes"]
    is_base = view["scenario"]["id"] == "base"

    land_vertices: set[str] = set()
    land_pairs: set[frozenset[str]] = set()
    for h in hexes.values():
        if h.get("fog"):
            continue
        terrain = h.get("terrain", "")
        if terrain in ("sea", "hidden"):
            continue
        verts = h["vertices"]
        land_vertices.update(verts)
        if is_base:
            n_v = len(verts)
            for i in range(n_v):
                land_pairs.add(frozenset((verts[i], verts[(i + 1) % n_v])))

    adjacency: dict[str, list[tuple[str, str]]] = {}
    for eid, e in edges.items():
        a, b = e["a"], e["b"]
        adjacency.setdefault(a, []).append((eid, b))
        adjacency.setdefault(b, []).append((eid, a))

    owned_vertices = {v for v, b in buildings.items() if b["owner"] == seat}
    owned_routes = {eid for eid, r in routes.items() if r["owner"] == seat}
    starts = set(owned_vertices)
    for eid in owned_routes:
        e = edges.get(eid)
        if e is not None:
            starts.add(e["a"])
            starts.add(e["b"])

    if is_base:
        remaining = min(2, 15 - len(owned_routes))
    else:
        remaining = 2

    distance: dict[str, int] = {v: 0 for v in starts}
    queue = deque(starts)
    while queue:
        v = queue.popleft()
        b = buildings.get(v)
        if b is not None and b["owner"] != seat:
            continue
        d_v = distance[v]
        for eid, other in adjacency.get(v, ()):
            if is_base and frozenset((v, other)) not in land_pairs:
                continue
            r = routes.get(eid)
            if r is not None and r["owner"] != seat:
                continue
            cost = d_v + (1 if r is None else 0)
            if cost <= remaining and cost < distance.get(other, 99):
                distance[other] = cost
                queue.append(other)

    count = 0
    for v in distance:
        if v not in land_vertices or v in buildings:
            continue
        if any(other in buildings for _, other in adjacency.get(v, ())):
            continue
        count += 1
    return count


def features_from_view(obs_or_view: dict[str, Any]) -> np.ndarray:
    """Extract the 26-element float32 state feature vector from an observation or view.

    Reads only player-visible public information and the acting seat's own
    private information (``view["you"]``). Works on Base and Seafarers (3p/4p)
    and skips fog hexes.
    """
    view = obs_or_view.get("view", obs_or_view)
    you = view["you"]
    seat = int(you["id"])
    players_list = view["players"]
    n_players = len(players_list)
    by_id = {int(p["id"]): p for p in players_list}
    target = float(view["scenario"]["target_score"])

    my_p = by_id[seat]
    my_vp = float(my_p["score"])
    rival_ids = [pid for pid in range(n_players) if pid != seat]
    rival_vps = [float(by_id[pid].get("visible_score", by_id[pid]["score"])) for pid in rival_ids]

    layout = view["layout"]
    buildings = view["buildings"]
    robber_hex = view.get("robber_hex")

    res_incomes: list[dict[str, float]] = [{r: 0.0 for r in RESOURCE_NAMES} for _ in range(n_players)]
    gold_incomes: list[float] = [0.0] * n_players

    for hid, h in layout["hexes"].items():
        if h.get("fog"):
            continue
        num = h.get("number")
        if num is None or hid == robber_hex:
            continue
        terrain = h.get("terrain", "")
        res_name = _TERRAIN_TO_RES.get(terrain)
        is_gold = terrain == "gold"
        if res_name is None and not is_gold:
            continue
        rate = (6 - abs(7 - int(num))) / 36.0
        for v in h["vertices"]:
            b = buildings.get(v)
            if b is None:
                continue
            mult = 1.0 if b["kind"] == "SETTLEMENT" else 2.0
            owner = int(b["owner"])
            if is_gold:
                gold_incomes[owner] += rate * mult
            else:
                res_incomes[owner][res_name] += rate * mult

    totals = [sum(res_incomes[i].values()) + gold_incomes[i] for i in range(n_players)]
    own_res_income = res_incomes[seat]
    my_income = totals[seat]
    max_rival_income = max((totals[i] for i in rival_ids), default=0.0)

    own_vertices = {v for v, b in buildings.items() if b["owner"] == seat}
    ports = [p for p in layout.get("ports", ()) if own_vertices.intersection(p["vertices"])]
    rates = {
        r: min(
            [4]
            + [
                int(p["ratio"])
                for p in ports
                if p.get("resource") is None or str(p["resource"]).upper() == r
            ]
        )
        for r in RESOURCE_NAMES
    }
    port_gain = sum(own_res_income[r] * (1.0 / rates[r] - 0.25) for r in RESOURCE_NAMES)

    own_settlements = 0
    own_cities = 0
    for b in buildings.values():
        if b["owner"] == seat:
            if b["kind"] == "SETTLEMENT":
                own_settlements += 1
            else:
                own_cities += 1

    own_longest_route = int(my_p["longest_route"])
    max_rival_route = max((int(by_id[i]["longest_route"]) for i in rival_ids), default=0)
    has_longest_route = bool(my_p["has_longest_route"])

    own_played_knights = int(my_p["played_knights"])
    max_rival_played_knights = max((int(by_id[i]["played_knights"]) for i in rival_ids), default=0)
    has_largest_army = bool(my_p["has_largest_army"])

    all_dev_cards = list(you.get("development_cards", ())) + list(you.get("new_development_cards", ()))
    own_held_knights = all_dev_cards.count("KNIGHT")
    own_vp_cards = all_dev_cards.count("VICTORY_POINT")

    own_hand_total = float(sum(you.get("resources", {}).values()))
    open_sites = _reachable_open_sites_from_view(view, seat)
    own_island_points = float(you.get("island_points", 0.0)) if view["scenario"]["id"] != "base" else 0.0

    return _assemble_features(
        players=n_players,
        target=target,
        my_vp=my_vp,
        rival_vps=rival_vps,
        my_income=my_income,
        max_rival_income=max_rival_income,
        own_res_income=own_res_income,
        port_gain=port_gain,
        own_cities=own_cities,
        own_settlements=own_settlements,
        own_longest_route=own_longest_route,
        max_rival_route=max_rival_route,
        has_longest_route=has_longest_route,
        own_played_knights=own_played_knights,
        own_held_knights=own_held_knights,
        max_rival_played_knights=max_rival_played_knights,
        has_largest_army=has_largest_army,
        own_vp_cards=own_vp_cards,
        own_hand_total=own_hand_total,
        open_sites_within_2_edges=open_sites,
        own_island_points=own_island_points,
    )


def features_from_position(pos: Any) -> np.ndarray:
    """Fast extractor directly from ``catan_engine.builder_features.Position``."""
    seat = pos.seat
    n_players = pos.players
    rival_ids = [i for i in range(n_players) if i != seat]

    scores = pos.scores()
    incomes = pos.production(include_robber=False)
    lengths = pos.lengths()
    rates = pos.trade_rates(seat)
    sites, _ = pos.expansion(seat)

    own_res_income = incomes[seat]
    totals = [sum(row.values()) for row in incomes]
    my_income = totals[seat]
    max_rival_income = max((totals[i] for i in rival_ids), default=0.0)

    port_gain = sum(own_res_income[r] * (1.0 / rates[r] - 0.25) for r in RESOURCE_NAMES)

    own_settlements = 0
    own_cities = 0
    for b in pos.board.buildings.values():
        if b.owner == seat:
            if b.kind is BuildingKind.SETTLEMENT:
                own_settlements += 1
            else:
                own_cities += 1

    own_longest_route = lengths[seat]
    max_rival_route = max((lengths[i] for i in rival_ids), default=0)
    has_longest_route = pos.route_owner == seat

    own_played_knights = pos.knights[seat]
    max_rival_played_knights = max((pos.knights[i] for i in rival_ids), default=0)
    has_largest_army = pos.army_owner == seat

    all_dev_cards = pos.cards + pos.new_cards
    own_held_knights = all_dev_cards.count("KNIGHT")
    own_vp_cards = all_dev_cards.count("VICTORY_POINT")

    own_hand_total = float(sum(pos.hand.values()))

    return _assemble_features(
        players=n_players,
        target=float(pos.target),
        my_vp=float(scores[seat]),
        rival_vps=[float(scores[i]) for i in rival_ids],
        my_income=my_income,
        max_rival_income=max_rival_income,
        own_res_income=own_res_income,
        port_gain=port_gain,
        own_cities=own_cities,
        own_settlements=own_settlements,
        own_longest_route=own_longest_route,
        max_rival_route=max_rival_route,
        has_longest_route=has_longest_route,
        own_played_knights=own_played_knights,
        own_held_knights=own_held_knights,
        max_rival_played_knights=max_rival_played_knights,
        has_largest_army=has_largest_army,
        own_vp_cards=own_vp_cards,
        own_hand_total=own_hand_total,
        open_sites_within_2_edges=len(sites),
        own_island_points=0.0,
    )


class StateValueMLP:
    """Pure-NumPy 2-layer win-probability MLP (d_in -> 32 -> 16 -> 1, tanh, sigmoid)."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.mean = np.ascontiguousarray(mean, dtype=np.float32)
        self.std = np.ascontiguousarray(std, dtype=np.float32)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w3 = np.ascontiguousarray(w3, dtype=np.float32).reshape(-1, 1)
        self.b3 = np.ascontiguousarray(b3, dtype=np.float32).reshape(1,)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    def predict_proba(self, x: np.ndarray) -> float | np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        is_1d = arr.ndim == 1
        if is_1d:
            z = (arr - self.mean) / self.std
            h1 = np.tanh(z @ self.w1 + self.b1)
            h2 = np.tanh(h1 @ self.w2 + self.b2)
            logit = float((h2 @ self.w3 + self.b3)[0])
            return _sigmoid_scalar(logit)
        z = (arr - self.mean) / self.std
        h1 = np.tanh(z @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        logits = (h2 @ self.w3 + self.b3).reshape(-1)
        return _sigmoid_array(logits)

    def predict_view(self, obs_or_view: dict[str, Any]) -> float:
        return float(self.predict_proba(features_from_view(obs_or_view)))

    def predict_position(self, pos: Any) -> float:
        return float(self.predict_proba(features_from_position(pos)))

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        meta_json = np.array(json.dumps(self.metadata, sort_keys=True))
        with open(dest, "wb") as fh:
            np.savez(
                fh,
                mean=self.mean,
                std=self.std,
                w1=self.w1,
                b1=self.b1,
                w2=self.w2,
                b2=self.b2,
                w3=self.w3,
                b3=self.b3,
                metadata_json=meta_json,
            )

    @classmethod
    def load(cls, path: str | Path) -> StateValueMLP:
        with np.load(path, allow_pickle=False) as data:
            meta_raw = data["metadata_json"].item() if "metadata_json" in data else "{}"
            metadata = json.loads(meta_raw) if isinstance(meta_raw, str) else {}
            return cls(
                mean=data["mean"],
                std=data["std"],
                w1=data["w1"],
                b1=data["b1"],
                w2=data["w2"],
                b2=data["b2"],
                w3=data["w3"],
                b3=data["b3"],
                metadata=metadata,
            )


def _bce_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = pos[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def _fit_l2_logistic(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    l2: float,
) -> tuple[float, float]:
    n_tr, d = X_tr.shape
    X_aug = np.hstack([X_tr, np.ones((n_tr, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.full(d + 1, l2, dtype=np.float64)
    reg[-1] = 0.0
    reg_mat = np.diag(reg)

    for _ in range(30):
        logits = X_aug @ theta
        p = _sigmoid_array(logits)
        grad = (X_aug.T @ (p - y_tr)) / n_tr + reg * theta
        w = np.clip(p * (1.0 - p), 1e-9, None)
        H = (X_aug.T * w) @ X_aug / n_tr + reg_mat
        H[d, d] += 1e-9
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        theta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    val_logits = X_va @ theta[:-1] + theta[-1]
    val_bce = _bce_from_logits(val_logits, y_va)
    val_auc = _roc_auc(y_va, _sigmoid_array(val_logits))
    return val_bce, val_auc


def fit_state_value_mlp(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | list[Any],
    *,
    seed: int = 0,
    epochs: int = 120,
    lr: float = 3e-3,
    l2: float = 1e-3,
    batch_size: int = 256,
    val_frac: float = 0.2,
) -> tuple[StateValueMLP, dict[str, Any]]:
    """Train a 2-layer win-probability MLP with board-grouped train/val split."""
    X_all = np.asarray(X, dtype=np.float64)
    y_all = np.asarray(y, dtype=np.float64).reshape(-1)
    groups_arr = np.asarray(groups)

    if X_all.ndim != 2 or len(X_all) != len(y_all) or len(groups_arr) != len(y_all):
        raise ValueError("X must be 2D and match lengths of y and groups")

    unique_groups = np.unique(groups_arr)
    if len(unique_groups) < 2:
        raise ValueError("at least 2 distinct groups are required for grouped train/val split")

    rng = np.random.default_rng(seed)
    perm_groups = unique_groups[rng.permutation(len(unique_groups))]
    n_val_groups = max(1, min(len(unique_groups) - 1, int(round(len(unique_groups) * val_frac))))
    val_group_set = set(perm_groups[:n_val_groups].tolist())
    val_mask = np.array([g in val_group_set for g in groups_arr.tolist()], dtype=bool)
    train_mask = ~val_mask

    X_train_raw, y_train = X_all[train_mask], y_all[train_mask]
    X_val_raw, y_val = X_all[val_mask], y_all[val_mask]

    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    X_tr = (X_train_raw - mean) / std
    X_va = (X_val_raw - mean) / std

    d_in = X_tr.shape[1]
    h1_dim, h2_dim = 32, 16

    w1 = rng.normal(0.0, math.sqrt(2.0 / (d_in + h1_dim)), size=(d_in, h1_dim))
    b1 = np.zeros(h1_dim, dtype=np.float64)
    w2 = rng.normal(0.0, math.sqrt(2.0 / (h1_dim + h2_dim)), size=(h1_dim, h2_dim))
    b2 = np.zeros(h2_dim, dtype=np.float64)
    w3 = rng.normal(0.0, math.sqrt(2.0 / (h2_dim + 1)), size=(h2_dim, 1))
    b3 = np.zeros(1, dtype=np.float64)

    params = [w1, b1, w2, b2, w3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0

    best_val_bce = float("inf")
    best_epoch = 0
    best_params = [p.copy() for p in params]
    patience = 18
    no_improve = 0

    n_train = len(y_train)
    eff_batch = max(1, min(int(batch_size), n_train))

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n_train)
        for start in range(0, n_train, eff_batch):
            idx = order[start : start + eff_batch]
            xb = X_tr[idx]
            yb = y_train[idx, None]
            nb = len(idx)

            a1 = np.tanh(xb @ w1 + b1)
            a2 = np.tanh(a1 @ w2 + b2)
            logits = a2 @ w3 + b3
            probs = _sigmoid_array(logits)

            dz3 = (probs - yb) / nb
            dw3 = a2.T @ dz3 + l2 * w3
            db3 = dz3.sum(axis=0)

            dz2 = (dz3 @ w3.T) * (1.0 - a2 * a2)
            dw2 = a1.T @ dz2 + l2 * w2
            db2 = dz2.sum(axis=0)

            dz1 = (dz2 @ w2.T) * (1.0 - a1 * a1)
            dw1 = xb.T @ dz1 + l2 * w1
            db1 = dz1.sum(axis=0)

            grads = (dw1, db1, dw2, db2, dw3, db3)
            step_t += 1
            b1_corr = 1.0 - beta1**step_t
            b2_corr = 1.0 - beta2**step_t
            for i, g in enumerate(grads):
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * g
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (g * g)
                m_hat = m_adam[i] / b1_corr
                v_hat = v_adam[i] / b2_corr
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        va_h1 = np.tanh(X_va @ w1 + b1)
        va_h2 = np.tanh(va_h1 @ w2 + b2)
        va_logits = (va_h2 @ w3 + b3).reshape(-1)
        val_bce = _bce_from_logits(va_logits, y_val)

        if val_bce < best_val_bce - 1e-7:
            best_val_bce = val_bce
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    bw1, bb1, bw2, bb2, bw3, bb3 = best_params
    va_h1 = np.tanh(X_va @ bw1 + bb1)
    va_h2 = np.tanh(va_h1 @ bw2 + bb2)
    va_logits = (va_h2 @ bw3 + bb3).reshape(-1)
    va_probs = _sigmoid_array(va_logits)

    val_bce = _bce_from_logits(va_logits, y_val)
    val_brier = float(np.mean((va_probs - y_val) ** 2))
    val_auc = _roc_auc(y_val, va_probs)

    linear_val_bce, linear_val_auc = _fit_l2_logistic(X_tr, y_train, X_va, y_val, l2=l2)

    metrics: dict[str, Any] = {
        "val_bce": float(val_bce),
        "val_brier": float(val_brier),
        "val_auc": float(val_auc),
        "linear_val_bce": float(linear_val_bce),
        "linear_val_auc": float(linear_val_auc),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "best_epoch": int(best_epoch),
    }

    metadata = {
        "feature_names": list(STATE_FEATURE_NAMES) if d_in == len(STATE_FEATURE_NAMES) else None,
        "d_in": int(d_in),
        "hidden": [h1_dim, h2_dim],
        "seed": int(seed),
        "lr": float(lr),
        "l2": float(l2),
        "metrics": metrics,
    }
    model = StateValueMLP(
        mean=mean,
        std=std,
        w1=bw1,
        b1=bb1,
        w2=bw2,
        b2=bb2,
        w3=bw3,
        b3=bb3,
        metadata=metadata,
    )
    return model, metrics
