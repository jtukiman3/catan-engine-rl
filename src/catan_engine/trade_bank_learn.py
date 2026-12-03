"""Decision-time value features and cross-fitted learners for the trade bank."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trade_bank import (_pool, check_load, load_layouts, load_points, load_snapshot, point_view,
                         restore_branch_state)
from .trade_bank_score import Labelled, cluster_ci, load_labels, rule_choices, score
from .trade_bank_value import FEATURE_NAMES as VALUE_FEATURE_NAMES
from .trade_bank_value import features as value_features
from .trade_bank_value import load_value
from .trade_rules import RuleContext


PHASES = ("early", "mid", "late")
MAPS = ("base", "ns", "fi")
RIDGE_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
BASE_FEATURE_NAMES = [
    "static_dv_self", "static_dv_partner", "static_dv_nonparties",
    "g_self", "g_partner", "gap", "partner_is_leader", "race_delta_self", "race_delta_partner",
    *(f"phase_{phase}" for phase in PHASES), *(f"map_{map_name}" for map_name in MAPS),
    "kind_respond", "cards_given", "cards_received", "offer_to_all", "no_trade",
]
INTERACTION_NAMES = [f"{name}_x_phase_{phase}"
                     for name in ("static_dv_self", "static_dv_partner", "static_dv_nonparties")
                     for phase in PHASES]
DESIGN_FEATURE_NAMES = BASE_FEATURE_NAMES + INTERACTION_NAMES
# These columns are differences from an omniscient afterstate value model. They need hidden hands and
# therefore cannot be reconstructed by a live deciding seat; every remaining column comes from PointView,
# the public map/kind/phase, or the offer itself.
PUBLIC_FEATURE_NAMES = [name for name in DESIGN_FEATURE_NAMES if not name.startswith("static_dv_")]


def feature_names(feature_set: str = "all") -> list[str]:
    if feature_set == "all":
        return list(DESIGN_FEATURE_NAMES)
    if feature_set == "public":
        return list(PUBLIC_FEATURE_NAMES)
    raise ValueError(f"unknown feature set {feature_set!r}")


def select_features(X: np.ndarray, feature_set: str = "all") -> np.ndarray:
    """Project full design rows onto a named feature set, preserving column order."""
    if feature_set == "all":
        return np.asarray(X)
    wanted = set(feature_names(feature_set))
    indices = [i for i, name in enumerate(DESIGN_FEATURE_NAMES) if name in wanted]
    return np.asarray(X)[..., indices]


def decision_features(blob: bytes, point: dict, branch: dict) -> np.ndarray:
    """Features for all seats immediately after the forced decision, before any play-out."""
    env, _, _ = restore_branch_state(blob, point, branch)
    matrix = np.stack([value_features(env.game, seat) for seat in range(len(env.game.players))])
    if matrix.shape != (4, len(VALUE_FEATURE_NAMES)):
        raise RuntimeError(f"expected decision features [4,{len(VALUE_FEATURE_NAMES)}], got {matrix.shape}")
    return matrix.astype(np.float32, copy=False)


def _featurize_worker(task):
    bank, point, branch_ids = task
    try:
        import torch
        torch.set_num_threads(1)
        blob = load_snapshot(Path(bank), point)
        branches = {branch["id"]: branch for branch in point["branches"]}
        matrices = [decision_features(blob, point, branches[bid]) for bid in branch_ids]
        return {"point_id": point["id"], "branch_ids": branch_ids, "x": matrices}
    except Exception as error:  # pragma: no cover - surfaced by the CLI with point identity
        import traceback
        return {"point_id": point["id"], "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-2000:]}


def cmd_featurize(args) -> None:
    check_load(force=args.force)
    bank, labels_path, out = Path(args.bank), Path(args.labels), Path(args.out)
    points = {point["id"]: point for point in load_points(bank)}
    labels = load_labels(labels_path)
    selected = [(points[pid], list(label["branches"])) for pid, label in labels.items() if pid in points]
    if args.limit:
        selected = selected[:args.limit]
    tasks = [(str(bank), point, branch_ids) for point, branch_ids in selected]
    results = {}
    started = time.perf_counter()
    workers = max(1, min(2, args.workers))
    with _pool(workers) as pool:
        for done, result in enumerate(pool.imap_unordered(_featurize_worker, tasks), 1):
            if "error" in result:
                raise RuntimeError(f"{result['point_id']}: {result['error']}\n{result['trace']}")
            results[result["point_id"]] = result
            elapsed = time.perf_counter() - started
            print(f"{done}/{len(tasks)} points, {elapsed / done:.3f} seconds/point", flush=True)
    point_ids, branch_ids, matrices = [], [], []
    for point, expected in selected:
        result = results[point["id"]]
        for bid, matrix in zip(expected, result["x"]):
            point_ids.append(point["id"]); branch_ids.append(bid); matrices.append(matrix)
    out.parent.mkdir(parents=True, exist_ok=True)
    shape = (0, 4, len(VALUE_FEATURE_NAMES))
    np.savez_compressed(out, point_id=np.asarray(point_ids), branch_id=np.asarray(branch_ids),
                        x=np.stack(matrices) if matrices else np.empty(shape, np.float32))
    elapsed = time.perf_counter() - started
    print(f"wrote {len(matrices)} branches for {len(selected)} points to {out}; "
          f"{elapsed / max(1, len(selected)):.3f} seconds/point", flush=True)


def load_decision_features(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        point_ids = data["point_id"].astype(str).tolist()
        branch_ids = data["branch_id"].astype(str).tolist()
        matrices = np.asarray(data["x"], dtype=np.float32)
    if len(point_ids) != len(branch_ids) or matrices.shape != (len(point_ids), 4, len(VALUE_FEATURE_NAMES)):
        raise ValueError("invalid decision feature archive")
    if len(set(zip(point_ids, branch_ids))) != len(point_ids):
        raise ValueError("duplicate (point, branch) in decision feature archive")
    return point_ids, branch_ids, matrices


def group_kfold(groups, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic group folds; a group is wholly train or test in every split."""
    groups = list(groups)
    unique = list(dict.fromkeys(groups))
    if len(unique) < 2:
        return []
    n_splits = min(max(2, n_splits), len(unique))
    ordered = sorted(unique, key=lambda group: hashlib.sha256(repr(group).encode()).hexdigest())
    array = np.arange(len(groups))
    folds = []
    for fold in range(n_splits):
        held = set(ordered[fold::n_splits])
        test = np.asarray([i for i, group in enumerate(groups) if group in held], dtype=int)
        train = array[~np.isin(array, test)]
        folds.append((train, test))
    return folds


def fit_ridge(X: np.ndarray, y: np.ndarray, l2: float) -> dict:
    """Standardized ridge with an unpenalized intercept."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    mean = X.mean(0) if len(X) else np.zeros(X.shape[1])
    scale = X.std(0) if len(X) else np.ones(X.shape[1])
    scale[scale < 1e-8] = 1.0
    z = (X - mean) / scale
    y_mean = float(y.mean()) if len(y) else 0.0
    lhs = z.T @ z + l2 * np.eye(X.shape[1])
    rhs = z.T @ (y - y_mean)
    try:
        coef = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return {"mean": mean, "scale": scale, "intercept": y_mean, "coef": coef, "l2": float(l2)}


def predict_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    return model["intercept"] + ((X - model["mean"]) / model["scale"]) @ model["coef"]


def choose_ridge_lambda(X: np.ndarray, y: np.ndarray, groups) -> float:
    folds = group_kfold(groups, min(4, len(set(groups))))
    if not folds:
        return 1.0
    losses = []
    for l2 in RIDGE_LAMBDAS:
        errors = []
        for train, test in folds:
            model = fit_ridge(X[train], y[train], l2)
            errors.extend((predict_ridge(model, X[test]) - y[test]) ** 2)
        losses.append(float(np.mean(errors)))
    return float(RIDGE_LAMBDAS[int(np.argmin(losses))])


def _network(width: int, n_features: int = len(DESIGN_FEATURE_NAMES)):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(n_features, width), torch.nn.ReLU(),
                               torch.nn.Linear(width, 1))


def _run_network(X, y, *, epochs: int, seed: int, mean, scale, validation=None):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = _network(32, X.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    z = torch.tensor((X - mean) / scale, dtype=torch.float32)
    target = torch.tensor(y[:, None], dtype=torch.float32)
    best, best_loss, best_epoch, stale = None, float("inf"), epochs, 0
    for epoch in range(max(1, epochs)):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(net(z), target)
        loss.backward(); optimizer.step()
        if validation is None:
            continue
        vx, vy = validation
        with torch.no_grad():
            pred = net(torch.tensor((vx - mean) / scale, dtype=torch.float32)).numpy()[:, 0]
        value = float(np.mean((pred - vy) ** 2))
        if value < best_loss - 1e-7:
            best_loss, best_epoch, stale = value, epoch + 1, 0
            best = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 25:
                break
    return net, best, best_epoch


def fit_mlp(X: np.ndarray, y: np.ndarray, groups, seed: int = 0) -> dict:
    """One-hidden-layer regression MLP; an inner group split selects the epoch count."""
    X, y = np.asarray(X, np.float32), np.asarray(y, np.float32)
    inner = group_kfold(groups, 5)
    if inner:
        train, valid = inner[0]
        mean, scale = X[train].mean(0), X[train].std(0)
        scale[scale < 1e-6] = 1.0
        _, _, epochs = _run_network(X[train], y[train], epochs=300, seed=seed, mean=mean, scale=scale,
                                    validation=(X[valid], y[valid]))
    else:
        epochs = 80
    mean, scale = X.mean(0), X.std(0)
    scale[scale < 1e-6] = 1.0
    net, _, _ = _run_network(X, y, epochs=epochs, seed=seed, mean=mean, scale=scale)
    return {"mean": mean, "scale": scale,
            "state": {name: value.detach().cpu().clone() for name, value in net.state_dict().items()},
            "epochs": int(epochs)}


def predict_mlp(model: dict, X: np.ndarray) -> np.ndarray:
    import torch
    X = np.asarray(X, np.float32)
    net = _network(32, X.shape[1]); net.load_state_dict(model["state"]); net.eval()
    with torch.no_grad():
        z = (X - model["mean"]) / model["scale"]
        return net(torch.tensor(z, dtype=torch.float32)).numpy()[:, 0]


def _offer_to_all(point: dict, bid: str) -> bool:
    return point["kind"] == "propose" and any(offer["routes"].get("all") == bid for offer in point["offers"])


def _branch_partner(point: dict, branch: dict, offer_to_all: bool) -> int | None:
    if branch["id"] == point["baseline"] or offer_to_all:
        return None
    if point["kind"] == "respond":
        return point["pending"]["from"]
    return branch.get("partner")


def build_feature_row(ctx: RuleContext, *, kind: str, map_name: str, phase: str, give: dict,
                      receive: dict, trade_partner: int, attributed_partner: int | None,
                      feature: dict, offer_to_all: bool, static_dv=(0.0, 0.0, 0.0)) -> list[float]:
    """The single source of truth for offline and live learner features."""
    race = ctx.race.value(ctx.pv, ctx.pv.me, give, receive, trade_partner)
    base_row = [
        *map(float, static_dv),
        float(feature.get("g_self", 0)), float(feature.get("g_partner", 0)),
        float(feature.get("gap", 0)), float(feature.get("partner_is_leader", False)),
        float(race[ctx.pv.me]), 0.0 if attributed_partner is None else float(race[attributed_partner]),
        *(float(phase == p) for p in PHASES), *(float(map_name == name) for name in MAPS),
        float(kind == "respond"), float(sum(give.values())), float(sum(receive.values())),
        float(offer_to_all), 0.0,
    ]
    static = base_row[:3]
    return base_row + [static[i] * float(phase == p) for i in range(3) for p in PHASES]


def build_design(bank: Path, labels_path: Path, feat_path: Path, predictor,
                 target: str = "v10", feature_set: str = "all") -> dict:
    points = {point["id"]: point for point in load_points(bank)}
    labels = load_labels(labels_path)
    layouts = load_layouts(bank)
    point_ids, branch_ids, matrices = load_decision_features(feat_path)
    values = predictor(list(matrices))
    state = {(pid, bid): (matrix, np.asarray(value, float))
             for pid, bid, matrix, value in zip(point_ids, branch_ids, matrices, values)}
    available = list(dict.fromkeys(point_ids))
    items = [Labelled(points[pid], labels[pid], target) for pid in available if pid in points and pid in labels]
    rows = []
    contexts = {}
    for item in items:
        point = item.point
        baseline = state.get((point["id"], point["baseline"]))
        if baseline is None:
            continue
        contexts[point["id"]] = RuleContext(point_view(point, layouts))
        base_value = baseline[1]
        branches = {branch["id"]: branch for branch in point["branches"]}
        for bid in item.branches():
            if bid == point["baseline"] or (point["id"], bid) not in state or bid not in branches:
                continue
            branch = branches[bid]
            dv = state[(point["id"], bid)][1] - base_value
            offer_all = _offer_to_all(point, bid)
            partner = _branch_partner(point, branch, offer_all)
            seat = point["seat"]
            nonparties = [s for s in range(item.n) if s != seat and s != partner]
            static_partner = 0.0 if partner is None else float(dv[partner])
            feature = branch.get("features") or point.get("features") or {}
            phase, map_name = point["public_phase"], point["map"]
            all_x = build_feature_row(
                contexts[point["id"]], kind=point["kind"], map_name=map_name, phase=phase,
                give=branch.get("give", {}), receive=branch.get("get", {}),
                trade_partner=branch.get("partner", point.get("pending", {}).get("from")),
                attributed_partner=partner, feature=feature, offer_to_all=offer_all,
                static_dv=(float(dv[seat]), static_partner, float(sum(dv[s] for s in nonparties))))
            rows.append({"point_id": point["id"], "branch_id": bid, "kind": point["kind"],
                         "split": point["split"], "group": (point["map"], point["board_index"]),
                         "x": select_features(np.asarray(all_x), feature_set).tolist(),
                         "static_self": float(dv[seat]),
                         "static_partner": static_partner, "partner": partner,
                         "y_self": item.dW(bid),
                         "y_partner": 0.0 if partner is None else item.dW(bid, partner)})
    return {"items": items, "rows": rows, "X": np.asarray([row["x"] for row in rows], np.float32),
            "y_self": np.asarray([row["y_self"] for row in rows], float),
            "y_partner": np.asarray([row["y_partner"] for row in rows], float),
            "groups": [row["group"] for row in rows], "feature_set": feature_set,
            "feature_names": feature_names(feature_set)}


def cross_fit(design: dict) -> dict:
    X, own, partner, groups = design["X"], design["y_self"], design["y_partner"], design["groups"]
    ridge = np.full(len(X), np.nan); ridge_partner = np.full(len(X), np.nan); mlp = np.full(len(X), np.nan)
    models = []
    for fold, (train, test) in enumerate(group_kfold(groups, 5)):
        l2 = choose_ridge_lambda(X[train], own[train], [groups[i] for i in train])
        own_model = fit_ridge(X[train], own[train], l2)
        partner_model = fit_ridge(X[train], partner[train], l2)
        mlp_model = fit_mlp(X[train], own[train], [groups[i] for i in train], seed=100 + fold)
        ridge[test] = predict_ridge(own_model, X[test])
        ridge_partner[test] = predict_ridge(partner_model, X[test])
        mlp[test] = predict_mlp(mlp_model, X[test])
        models.append(own_model)
    if np.isnan(ridge).any():
        ridge[np.isnan(ridge)] = 0; ridge_partner[np.isnan(ridge_partner)] = 0; mlp[np.isnan(mlp)] = 0
    coef = np.mean([model["coef"] for model in models], axis=0) if models else np.zeros(X.shape[1])
    return {"ridge": ridge, "ridge_partner": ridge_partner, "mlp": mlp, "ridge_coef": coef}


def joint_surplus_choice(branch_ids, baseline: str, self_values, partner_values) -> str:
    """Max-product welfare choice among mutually positive alternatives."""
    best, best_product = baseline, -math.inf
    for bid, own, partner in zip(branch_ids, self_values, partner_values):
        if bid != baseline and own > 0 and partner > 0 and own * partner > best_product:
            best, best_product = bid, own * partner
    return best


def policy_choices(design: dict, predictions: dict) -> dict:
    rows_by_point = defaultdict(list)
    for index, row in enumerate(design["rows"]):
        rows_by_point[row["point_id"]].append((index, row))
    learned = (("L-ridge-pub", "L-mlp-pub") if design.get("feature_set") == "public"
               else ("L-ridge", "L-mlp"))
    ridge_name, mlp_name = learned
    out = {kind: {name: {} for name in ("V1", "V1-margin", "JS-V", ridge_name, mlp_name, "JS-L")}
           for kind in ("propose", "respond")}
    for item in design["items"]:
        point, alternatives = item.point, rows_by_point[item.point["id"]]
        base, kind = point["baseline"], point["kind"]

        def maximum(values, threshold=0.0):
            best, value = base, threshold
            for (index, row), candidate in zip(alternatives, values):
                if candidate > value:
                    best, value = row["branch_id"], candidate
            return best

        static_self = [row["static_self"] for _, row in alternatives]
        static_partner = [row["static_partner"] for _, row in alternatives]
        ridge = [predictions["ridge"][index] for index, _ in alternatives]
        ridge_partner = [predictions["ridge_partner"][index] for index, _ in alternatives]
        mlp = [predictions["mlp"][index] for index, _ in alternatives]
        bids = [row["branch_id"] for _, row in alternatives]
        out[kind]["V1"][point["id"]] = maximum(static_self)
        out[kind]["V1-margin"][point["id"]] = maximum(static_self, .005)
        out[kind]["JS-V"][point["id"]] = joint_surplus_choice(bids, base, static_self, static_partner)
        out[kind][ridge_name][point["id"]] = maximum(ridge)
        out[kind][mlp_name][point["id"]] = maximum(mlp)
        out[kind]["JS-L"][point["id"]] = joint_surplus_choice(bids, base, ridge, ridge_partner)
    return out


def _quality_lines(design: dict, predictions: dict, choices: dict) -> list[str]:
    lines = ["## Out-of-fold prediction quality", "",
             "| kind | model | correlation | R² | top-choice agreement |", "|---|---|---|---|---|"]
    for kind in ("propose", "respond"):
        indices = [i for i, row in enumerate(design["rows"]) if row["kind"] == kind]
        items = [item for item in design["items"] if item.point["kind"] == kind]
        suffix = "-pub" if design.get("feature_set") == "public" else ""
        for name, key in ((f"L-ridge{suffix}", "ridge"), (f"L-mlp{suffix}", "mlp")):
            y = design["y_self"][indices]; pred = predictions[key][indices]
            corr = float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 and np.std(y) and np.std(pred) else float("nan")
            denominator = float(np.sum((y - y.mean()) ** 2)) if len(y) else 0.0
            r2 = 1 - float(np.sum((y - pred) ** 2)) / denominator if denominator else float("nan")
            agreements = []
            for item in items:
                labelled = max(item.branches(), key=lambda bid: item.dW(bid))
                agreements.append(choices[kind][name].get(item.point["id"]) == labelled)
            agreement = float(np.mean(agreements)) if agreements else float("nan")
            lines.append(f"| {kind} | {name} | {corr:.3f} | {r2:.3f} | {agreement:.3f} |")
    return lines + [""]


def _coefficient_lines(coef: np.ndarray, names=DESIGN_FEATURE_NAMES) -> list[str]:
    order = np.argsort(-np.abs(coef))
    lines = ["## L-ridge standardized coefficients", "",
             "Mean coefficient across the five outer-fold fits.", "", "| feature | coefficient |", "|---|---|"]
    lines.extend(f"| {names[i]} | {coef[i]:+.6f} |" for i in order)
    return lines + [""]


def _materialize_features(bank: Path, items: list[Labelled], out: Path) -> None:
    point_ids, branch_ids, matrices = [], [], []
    for item in items:
        blob = load_snapshot(bank, item.point)
        branches = {branch["id"]: branch for branch in item.point["branches"]}
        for bid in item.branches():
            if bid in branches:
                point_ids.append(item.point["id"]); branch_ids.append(bid)
                matrices.append(decision_features(blob, item.point, branches[bid]))
    np.savez_compressed(out, point_id=np.asarray(point_ids), branch_id=np.asarray(branch_ids), x=np.stack(matrices))


def _fit_full(design: dict) -> tuple[dict, dict]:
    X, own, partner, groups = design["X"], design["y_self"], design["y_partner"], design["groups"]
    l2 = choose_ridge_lambda(X, own, groups)
    models = {"ridge": fit_ridge(X, own, l2), "ridge_partner": fit_ridge(X, partner, l2),
              "mlp": fit_mlp(X, own, groups, seed=900)}
    predictions = {"ridge": predict_ridge(models["ridge"], X),
                   "ridge_partner": predict_ridge(models["ridge_partner"], X),
                   "mlp": predict_mlp(models["mlp"], X)}
    return models, predictions


def _gold_lines(bank: Path, labels_path: Path, predictor, training: dict, models: dict) -> list[str]:
    if not labels_path.exists():
        return ["## Gold check", "", f"Gold labels not found: {labels_path}", ""]
    points = {point["id"]: point for point in load_points(bank)}
    labels = load_labels(labels_path)
    items = [Labelled(points[pid], label, "win") for pid, label in labels.items() if pid in points]
    import tempfile
    with tempfile.TemporaryDirectory(prefix="trade-bank-gold-") as directory:
        feat_path = Path(directory) / "features.npz"
        _materialize_features(bank, items, feat_path)
        gold = build_design(bank, labels_path, feat_path, predictor, "win", training.get("feature_set", "all"))
    pred = {"ridge": predict_ridge(models["ridge"], gold["X"]),
            "ridge_partner": predict_ridge(models["ridge_partner"], gold["X"]),
            "mlp": predict_mlp(models["mlp"], gold["X"])}
    choices = policy_choices(gold, pred)
    ttb = rule_choices(gold["items"], load_layouts(bank), None)
    lines = ["## Gold check (real win labels)", "",
             "Models are fitted on the available surrogate rows; gold boards are disjoint.", "",
             "| kind | rule | J − J(TTB), board-clustered 95% CI |", "|---|---|---|"]
    for kind in ("propose", "respond"):
        subset = [item for item in gold["items"] if item.point["kind"] == kind]
        for name in choices[kind]:
            values, clusters, weights = [], [], []
            for item in subset:
                pid = item.point["id"]
                selected, baseline = choices[kind][name].get(pid), ttb[kind]["ttb"][pid]
                if selected in item.win and baseline in item.win:
                    values.append(item.dW(selected) - item.dW(baseline))
                    clusters.append((item.point["map"], item.point["board_index"]))
                    weights.append(item.point["weight"])
            ci = cluster_ci(values, clusters, weights)
            lines.append(f"| {kind} | {name} | {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}] |")
    return lines + [""]


def cmd_evaluate(args) -> None:
    bank, labels_path, feat_path, out = map(Path, (args.bank, args.labels, args.feats, args.out))
    import torch
    torch.set_num_threads(1)
    predictor = load_value(labels_path.parent / "v-model.pt", "mlp")
    design = build_design(bank, labels_path, feat_path, predictor, "v10", args.features)
    if not design["rows"]:
        raise SystemExit("no labelled non-baseline branches have decision features")
    predictions = cross_fit(design)
    choices = policy_choices(design, predictions)
    report = score(bank, labels_path, None, target="v10", extra_choices=choices,
                   point_ids={item.point["id"] for item in design["items"]})
    lines = [report.rstrip(), "", *_quality_lines(design, predictions, choices),
             *_coefficient_lines(predictions["ridge_coef"], design["feature_names"])]
    models, _ = _fit_full(design)
    gold_path = labels_path.parent / "gold-labels.jsonl"
    lines.extend(_gold_lines(bank, gold_path, predictor, design, models))
    text = "\n".join(lines).rstrip() + "\n"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text)
    print(text)


def cmd_export_ridge(args) -> None:
    bank, labels_path, feat_path, out = map(Path, (args.bank, args.labels, args.feats, args.out))
    import torch
    torch.set_num_threads(1)
    predictor = load_value(labels_path.parent / "v-model.pt", "mlp")
    design = build_design(bank, labels_path, feat_path, predictor, "v10", args.features)
    if not design["rows"]:
        raise SystemExit("no labelled non-baseline branches have decision features")
    l2 = choose_ridge_lambda(design["X"], design["y_self"], design["groups"])
    model = fit_ridge(design["X"], design["y_self"], l2)
    payload = {"features": design["feature_names"],
               "mean": model["mean"].tolist(), "scale": model["scale"].tolist(),
               "intercept": model["intercept"], "coef": model["coef"].tolist(), "l2": model["l2"],
               "n_rows": len(design["rows"]),
               "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {payload['n_rows']} rows, l2={l2:g}, to {out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_learn")
    sub = parser.add_subparsers(dest="command", required=True)
    feat = sub.add_parser("featurize")
    feat.add_argument("--bank", required=True); feat.add_argument("--labels", required=True)
    feat.add_argument("--out", required=True); feat.add_argument("--workers", type=int, default=2)
    feat.add_argument("--limit", type=int, default=0); feat.add_argument("--force", action="store_true")
    feat.set_defaults(func=cmd_featurize)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--bank", required=True); evaluate.add_argument("--labels", required=True)
    evaluate.add_argument("--feats", required=True); evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--features", choices=("all", "public"), default="all")
    evaluate.set_defaults(func=cmd_evaluate)
    export = sub.add_parser("export-ridge")
    export.add_argument("--bank", default="work/trade-bank/bank")
    export.add_argument("--labels", default="work/trade-bank/surrogate-labels.jsonl")
    export.add_argument("--feats", default="work/trade-bank/decision-feats.npz")
    export.add_argument("--features", choices=("all", "public"), default="public")
    export.add_argument("--out", default="work/trade-bank/l-ridge-public.json")
    export.set_defaults(func=cmd_export_ridge)
    args = parser.parse_args(argv); args.func(args)


if __name__ == "__main__":
    main()
