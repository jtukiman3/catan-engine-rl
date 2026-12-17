#!/usr/bin/env python3
"""State-compression milestone 1d: which parts of the raw state matter, per game mode.

A thin per-mode layer over ``compression_tokens`` (M1c, base bbb). It runs a CPU-light
subset of M1c on any 4-player token corpus (C&K, Seafarers New Shores, combined) and
asks WHICH fields and token slots carry the win signal in each mode:

- controls: own VP and VP margin (``hand.true_vp`` minus the best opponent
  ``player.rK.public_vp``), logistic, read from the raw flat vector;
- full-state references: L2 logistic and HGB on the flat vector (columns that vary
  on train), one set-transformer seed;
- access: the L1 raw-field path at k in {4, 8, 16, 32} (and its L2 refit), greedy
  token-slot selection at k in {2, 4, 8, 16};
- bandwidth: PLS at d in {2, 8};
- descriptive: HGB split-gain share and L1 picks grouped into field FAMILIES
  (barbarians, knights, city improvements, commodities, ships, islands, pirate...),
  and set-transformer pooling attention mass by token type and stage.

Recovery = (L_vpmargin - L) / (L_vpmargin - L_best), where L_best is the test loss of
the full-state model (logit_flat, hgb_flat or attn_full) with the best VAL loss.

Splits: by ``board_index`` % 10 (8 val, 9 test, else train), as in M1c. In the
initial-placement corpora every game has its own board index (C&K: its own random
board; Seafarers / combined: one fixed layout, so this is a split by game seed).
Stage cutpoints are row-count terciles of round on train. Optional subsampling keeps
whole games (deterministic in ``--seed``). Skipped vs M1c: MLPs, bottlenecks, Builder-56
and dynamic retention. Development data: exploratory.

    prepare --tokens DIR --out OUT [--max-games 3000]
    flat    --out OUT            # controls, logit/HGB flat, PLS, L1 path
    slots   --out OUT            # greedy slot selection (compression_tokens.stage_slots)
    attn    --out OUT            # one set-transformer seed + attention mass
    report  --out OUT --mode NAME
    compare --base M1C_DIR --mode NAME=DIR ... --out FILE.md
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_tokens as ct  # noqa: E402

STAGES = cb.STAGES
SPLITS = ct.SPLITS
KS_FIELDS = (4, 8, 16, 32)
KS_SLOTS = ct.KS_SLOTS  # (2, 4, 8, 16)
DIMS = (2, 8)
FULL_REFS = ("logit_flat", "hgb_flat", "attn_full")


# ====================================================================== prepare (whole-game subsample)

def select_tasks(paths: list[Path], max_games: int | None, seed: int) -> tuple[set[str] | None, int]:
    """Task ids of a deterministic whole-game subsample (None = keep all) and the corpus game count."""
    tasks = [g["task_id"] for p in paths for g in json.loads(p.with_suffix(".json").read_text())["games"]]
    if max_games is None or max_games >= len(tasks):
        return None, len(tasks)
    keep = np.random.default_rng(seed).choice(len(tasks), max_games, replace=False)
    return {tasks[i] for i in keep}, len(tasks)


def prepare(tokens_dir: Path, out: Path, *, max_games: int | None, seed: int, allow_partial: bool = False,
            log=print) -> dict:
    """Write ``out/cache`` in ``compression_tokens.prepare``'s format (no Builder-56), keeping whole games.

    Two passes into ``.npy`` memmaps, so the full corpus is never held in memory."""
    tokens_dir, out = Path(tokens_dir), Path(out)
    layout = json.loads((tokens_dir / "layout.json").read_text())
    paths = ct._token_chunks(tokens_dir, allow_partial)
    keep, total = select_tasks(paths, max_games, seed)
    plan, games = [], []
    width, rows, players, shape = 0, 0, 0, None
    for path in paths:
        manifest = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as data:
            offsets = data["offsets"]
            mask = data["mask"]
            keys = data["keys"]
            shape = (data["tokens"].shape[2], data["flat"].shape[1]) if shape is None else shape
        ranges = []
        for g, game in enumerate(manifest["games"]):
            if keep is not None and game["task_id"] not in keep:
                continue
            lo, hi = int(offsets[g]), int(offsets[g + 1])
            ranges.append((lo, hi, len(games)))
            games.append({"task_id": game["task_id"], "board_index": int(game["board_index"]),
                          "seed": game.get("seed"), "winner": game["winner"], "turns": game["turns"]})
            width = max(width, int(mask[lo:hi].sum(1).max()))
            players = max(players, int(keys[lo:hi, 1].max()) + 1)
            rows += hi - lo
        if ranges:
            plan.append((path, ranges))
    if not games:
        raise SystemExit("no games selected")
    F, flat_width = shape
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap
    arrays = {"tokens": mm(cache / "tokens.npy", "w+", np.float16, (rows, width, F)),
              "types": mm(cache / "types.npy", "w+", np.int8, (rows, width)),
              "slots": mm(cache / "slots.npy", "w+", np.int16, (rows, width)),
              "flat": mm(cache / "flat.npy", "w+", np.float16, (rows, flat_width)),
              "keys": mm(cache / "keys.npy", "w+", np.int32, (rows, 5)),
              "won": mm(cache / "won.npy", "w+", np.float32, (rows,)),
              "game": mm(cache / "game.npy", "w+", np.int32, (rows,))}
    at = 0
    for path, ranges in plan:
        with np.load(path) as data:
            loaded = {k: data[k] for k in ("tokens", "types", "slots", "flat", "keys", "won")}
        for lo, hi, g in ranges:
            n = hi - lo
            if loaded["types"][lo:hi, width:].any():
                raise AssertionError("tokens are not packed at the front")
            for k in ("tokens", "types", "slots"):
                arrays[k][at:at + n] = loaded[k][lo:hi, :width]
            for k in ("flat", "keys", "won"):
                arrays[k][at:at + n] = loaded[k][lo:hi]
            if not np.all(loaded["keys"][lo:hi, 4] == games[g]["board_index"]):
                raise AssertionError("row board index differs from its game's board")
            arrays["game"][at:at + n] = g
            at += n
        del loaded
    for a in arrays.values():
        a.flush()
    meta = {"tokens_dir": str(tokens_dir), "builder_dir": None, "partial": not (tokens_dir / "extract.json").exists(),
            "games": games, "rows": int(rows), "width": int(width), "players": int(players),
            "subsample": {"games": len(games), "of": total, "seed": seed}, **layout}
    (cache / "meta.json").write_text(json.dumps(meta))
    log(f"prepared {len(games)} of {total} games, {rows} rows, token width {width}, players {players}, "
        f"flat width {flat_width}")
    return meta


# ====================================================================== field families

# Ordered (family, regex on the field name, i.e. the part after the slot); first match wins.
FAMILIES = (
    ("VP (true/public/buildings)", r"^(true_vp|public_vp|score_buildings)$"),
    ("barbarians", r"^barbarian_"),
    ("dev cards / army", r"^dev_|development|hidden_vp_cards|largest_army|^played_knights$"),
    ("knights / defender", r"knight|^defender|^score_defender$"),
    ("city improvements / metropolis", r"^improve_|metropolis|^score_progress$"),
    ("commodities", r"^com_|^bank_(cloth|paper|coin)$|^fleet_(cloth|paper|coin)$"),
    ("progress cards", r"^progress_|^track_|^card_|^progress$"),
    ("merchant / fleet", r"merchant|^fleet_"),
    ("walls", r"^walls?$"),
    ("ships / longest route", r"^ships$|longest_route"),
    ("islands", r"island|^bonus_points$"),
    ("pirate", r"^pirate$"),
    ("robber", r"robber"),
    ("hand resources / size", r"^res_|^hand_count$"),
    ("board pieces (roads/settl./cities)", r"^(roads|settlements|cities)$|^settlements_r|^cities_r"),
    ("production (pips/numbers/terrain)", r"^pips|^number$|^hot$|^terrain_|^land_hexes$"),
    ("ports", r"port_"),
    ("turn / phase / bank / mode", r"^(turn|round)$|^phase_|^current|^bank_|^target_score$|^players_|^mode_|"
                                   r"^domestic_trade$|^rel_r"),
    ("geometry / identity", r"^(x|y|present)$|^owner_r|^kind_(settlement|city)$"),
)


def family_of(flat_name: str) -> str:
    field = flat_name.rsplit(".", 1)[-1]
    for family, pattern in FAMILIES:
        if re.search(pattern, field):
            return family
    return "other"


def family_shares(pairs) -> dict[str, float]:
    """{family: summed share} from (flat name, share) pairs."""
    out: dict[str, float] = {}
    for name, share in pairs:
        f = family_of(name)
        out[f] = out.get(f, 0.0) + float(share)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ====================================================================== stage: flat

def vp_columns(names: list[str], players: int) -> tuple[int, list[int]]:
    own = names.index("hand.true_vp")
    opp = [names.index(f"player.r{r}.public_vp") for r in range(1, players)]
    return own, opp


def stage_flat(out: Path, *, seed: int, hgb_iters: int, leaf_grid: tuple[int, ...], l1_games: int | None,
               pls_games: int | None, log, parts=("control", "logit", "hgb", "pls", "l1"), tag: str = "flat") -> None:
    data = ct.Data(out)
    tr = data.split["train"]
    w = cb.game_weights(tr.g, tr.games)
    preds: dict = {}
    info: dict = {"cuts": data.cuts, "games": {s: data.split[s].games for s in SPLITS}}
    t0 = time.time()
    preds["constant"] = {s: np.full(len(data.split[s].y), float(np.average(tr.y, weights=w))) for s in ("val", "test")}
    all_names = data.meta["flat_names"]
    if "control" in parts:
        own, opp = vp_columns(all_names, data.meta["players"])
        flat = data.arrays["flat"]
        raw = {}
        for s in SPLITS:
            idx = data.rows[s]
            vp = np.asarray(flat[idx, own], dtype=np.float64)
            best_opp = np.max(np.stack([np.asarray(flat[idx, j], dtype=np.float64) for j in opp], 1), 1)
            raw[s] = np.stack([vp, vp - best_opp], 1)
        mean, std = raw["train"].mean(0), raw["train"].std(0)
        std[std == 0] = 1.0
        V = {s: (raw[s] - mean) / std for s in SPLITS}
        for method, idx in (("vp", [0]), ("vp_margin", [0, 1])):
            beta = cb.fit_logistic(cb.design(V["train"], idx), tr.y, w, lam=1e-4)
            preds[method] = {s: cb.predict_logistic(V[s], idx, beta) for s in ("val", "test")}
        info["control"] = {"vp": all_names[own], "opponents": [all_names[j] for j in opp]}
        log(f"controls done {time.time() - t0:.0f}s")
    cols = data.flat_columns()
    names = [all_names[j] for j in cols]
    info["flat_columns"] = {"total": len(all_names), "varying": int(len(cols))}
    X = data.matrix("flat", cols)
    log(f"flat matrix {X['train'].shape} ({time.time() - t0:.0f}s)")
    if "logit" in parts:
        ct._flat_logit(X, data, preds, info, log)
        ct.save_preds(out, tag, preds, info)
    if "hgb" in parts:
        _hgb(X, data, names, preds, info, seed=seed, hgb_iters=hgb_iters, leaf_grid=leaf_grid, log=log)
        ct.save_preds(out, tag, preds, info)
        log(f"HGB flat done {time.time() - t0:.0f}s")
    if "pls" in parts:
        saved, ct.DIMS = ct.DIMS, DIMS  # _flat_pls loops over the module-level DIMS
        try:
            ct._flat_pls(X, data, preds, info, seed=seed, pls_games=pls_games)
        finally:
            ct.DIMS = saved
        ct.save_preds(out, tag, preds, info)
        log(f"PLS done {time.time() - t0:.0f}s")
    if "l1" in parts:
        p, l1info = ct.l1_path(X, data, names, ks=KS_FIELDS, max_nnz=2 * max(KS_FIELDS), sample_games=l1_games,
                               seed=seed, log=log)
        preds.update(p)
        info["l1"] = l1info
    info["seconds"] = round(time.time() - t0, 1)
    ct.save_preds(out, tag, preds, info)
    log(f"flat stage done {time.time() - t0:.0f}s")


def _hgb(X, data: ct.Data, names: list[str], preds: dict, info: dict, *, seed: int, hgb_iters: int,
         leaf_grid: tuple[int, ...], log) -> None:
    splits = {s: cb.Split(X[s], data.split[s].y, data.split[s].g, data.split[s].rounds, data.split[s].board)
              for s in SPLITS}
    allc = list(range(len(names)))
    fit = cb.fit_hgb(splits["train"], splits["val"], allc, leaf_grid=leaf_grid, max_iter=hgb_iters, every=25,
                     seed=seed, log=log, label="flat")
    preds["hgb_flat"] = {s: cb.hgb_predict(fit, X[s], allc) for s in ("val", "test")}
    info["hgb_flat"] = {k: v for k, v in fit.items() if k != "model"}
    try:  # split-gain shares from sklearn's private tree structures; descriptive only
        gain = np.zeros(len(names))
        for tree in fit["model"]._predictors[:fit["iters"]]:
            nodes = tree[0].nodes
            internal = nodes[nodes["is_leaf"] == 0]
            np.add.at(gain, internal["feature_idx"], internal["gain"])
        share = gain / gain.sum()
        order = np.argsort(-share)
        info["hgb_flat_top_gain"] = [[names[j], float(share[j])] for j in order[:25]]
        info["hgb_gain_all"] = [[names[j], float(share[j])] for j in order if share[j] > 0]
    except Exception as error:  # noqa: BLE001
        log(f"hgb gain importances unavailable: {error}")
        info["hgb_flat_top_gain"] = None


# ====================================================================== stage: attn (one seed, no retention)

def attention_stats(data: ct.Data, rows: np.ndarray, att: np.ndarray, stage: np.ndarray) -> dict:
    """Pooling mass (null token excluded, renormalised) by token type and mode-relevant category, per stage.

    ``share`` = mean over rows of the summed mass of the category's tokens; ``per_token`` = mean mass of
    one such token over the uniform mass 1/n_tokens of its row; ``tokens_per_row`` = mean count."""
    from catan_engine.state_tokens import FIELD_INDEX
    P = data.meta["players"]
    tokens = np.asarray(data.arrays["tokens"][rows], dtype=np.float32)
    types = np.asarray(data.arrays["types"][rows])
    mass = att[:, 1:].copy()
    mass[types == 0] = 0
    null_share = att[:, 0]
    mass /= mass.sum(1, keepdims=True)
    uniform = 1.0 / (types > 0).sum(1)
    hx, bd, pl = FIELD_INDEX["hex"], FIELD_INDEX["building"], FIELD_INDEX["player"]
    is_hex, is_b, is_p = types == 1, types == 2, types == 3
    cats: dict[str, np.ndarray] = {f"type:{name}": types == t for t, name in enumerate(ct.TYPES) if t}
    f = lambda m, name: tokens[:, :, m[name]]  # noqa: E731
    cats["hex sea"] = is_hex & (f(hx, "terrain_sea") > 0)
    cats["hex hidden (fog)"] = is_hex & (f(hx, "terrain_hidden") > 0)
    cats["hex gold"] = is_hex & (f(hx, "terrain_gold") > 0)
    land = is_hex & (f(hx, "terrain_sea") == 0) & (f(hx, "terrain_hidden") == 0)
    pips = f(hx, "pips")
    for lo, hi, label in ((0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 5, "5 (6/8)")):
        cats[f"land hex pips {label}"] = land & (pips >= lo) & (pips <= hi)
    cats["hex with robber"] = is_hex & (f(hx, "robber") > 0)
    cats["hex with pirate"] = is_hex & (f(hx, "pirate") > 0)
    cats["hex with merchant"] = is_hex & (f(hx, "merchant") > 0)
    own = f(hx, "settlements_r0") + f(hx, "cities_r0") + f(hx, "knights_r0")
    opp = sum(f(hx, f"settlements_r{r}") + f(hx, f"cities_r{r}") + f(hx, f"knights_r{r}") for r in range(1, P))
    cats["hex touched by me"] = is_hex & (own > 0)
    cats["hex touched by opponents only"] = is_hex & (own == 0) & (opp > 0)
    cats["hex untouched"] = is_hex & (own == 0) & (opp == 0)
    mine = f(bd, "owner_r0") > 0
    for kind in ("settlement", "city", "metropolis", "knight"):
        k = is_b & (f(bd, f"kind_{kind}") > 0)
        cats[f"own {kind}"] = k & mine
        cats[f"opponent {kind}"] = k & ~mine
    cats["knight active"] = is_b & (f(bd, "kind_knight") > 0) & (f(bd, "knight_active") > 0)
    cats["city with wall"] = is_b & (f(bd, "wall") > 0)
    cats["player r0 (me)"] = is_p & (f(pl, "rel_r0") > 0)
    cats["player opponents"] = is_p & (f(pl, "rel_r0") == 0)
    vp = np.where(is_p, f(pl, "public_vp"), -np.inf)
    leader = is_p & (vp == vp.max(1, keepdims=True))
    cats["player = public VP leader (ties incl.)"] = leader
    cats["player not leading"] = is_p & ~leader
    out: dict = {}
    for s_index, s_name in [(-1, "all")] + list(enumerate(STAGES)):
        sel = np.ones(len(rows), bool) if s_index < 0 else stage == s_index
        block = {"rows": int(sel.sum()), "null_token_share": float(null_share[sel].mean())}
        for name, m in cats.items():
            m_s = m[sel]
            count = m_s.sum()
            block[name] = {"share": float((mass[sel] * m_s).sum(1).mean()),
                           "per_token": float((mass[sel] / uniform[sel, None])[m_s].mean()) if count else None,
                           "tokens_per_row": float(m_s.sum(1).mean())}
        out[s_name] = block
    return out


def stage_attn(out: Path, *, seed: int, minutes: float, max_steps: int, batch: int, sample: int, log) -> None:
    torch = ct._torch(int(os.environ.get("OMP_NUM_THREADS", "3")))
    torch.manual_seed(seed)
    data = ct.Data(out)
    batches = ct.TokenBatches(torch, data, sample=sample, seed=seed)
    tr, va = data.split["train"], data.split["val"]
    w = cb.game_weights(tr.g, tr.games)
    rows = data.rows
    y = torch.from_numpy(tr.y.astype(np.float32))
    model = ct.make_set_model(torch, batches.F)
    info: dict = {"seed": seed, "params": int(sum(p.numel() for p in model.parameters())),
                  "games": {s: data.split[s].games for s in SPLITS}}

    def full_batch(idx, rng):
        x, t, m = batches.get(rows["train"][idx])
        return model(x, t, m)[0], y[torch.from_numpy(idx)]

    info["full"] = ct.train_torch(model, full_batch, len(tr.y),
                                  lambda: ct.predict_set(torch, model, batches, rows["val"]), va, steps=max_steps,
                                  lr=1e-3, batch=batch, seed=seed, eval_every=500, weights=w, log=log,
                                  label=f"attn s{seed}", seconds=minutes * 60)
    torch.save(model.state_dict(), Path(out) / f"attn-s{seed}.pt")
    preds = {f"attn_full@s{seed}": {}}
    for s in ("val", "test"):
        p, att = ct.predict_set(torch, model, batches, rows[s], want_att=True)
        preds[f"attn_full@s{seed}"][s] = p
        if s == "val":
            info["attention"] = attention_stats(data, rows[s], att, data.stage(s))
            mass = ct.slot_mass(data, rows[s], att)
            order = np.argsort(-mass)[:16]
            info["top_attention_slots_val"] = [[data.meta["slot_names"][j], float(mass[j])] for j in order]
        del att
    ct.save_preds(out, f"attn-s{seed}", preds, info)
    log(f"attn seed {seed} done ({info['full']['seconds']:.0f}s training)")


# ====================================================================== report

def summarise(out: Path, *, draws: int, seed: int) -> dict:
    """Per-method val/test/stage losses, recovery vs the VP+margin control and the best-val full model,
    and paired board-bootstrap differences against that full model."""
    data = ct.Data(out)
    preds, infos = ct.load_all_preds(out)
    val, test = data.split["val"], data.split["test"]
    st_val, st_test = data.stage("val"), data.stage("test")
    groups: dict[str, list[str]] = {}
    for m in preds:
        groups.setdefault(m.split("@")[0], []).append(m)
    per_game, metrics = {}, {}
    for base, members in sorted(groups.items()):
        tests, stages, vals = [], [], []
        for m in sorted(members):
            rl = cb.row_log_loss(preds[m]["test"], test.y)
            tests.append(cb.per_game(rl, test.g, test.games))
            stages.append({s: cb.per_game(rl, test.g, test.games, st_test == i) for i, s in enumerate(STAGES)})
            vals.append(cb.game_loss(preds[m]["val"], val))
        mg = np.mean(tests, 0)
        ms = {s: np.mean([g[s] for g in stages], 0) for s in STAGES}
        per_game[base] = (mg, ms)
        metrics[base] = {"val": float(np.mean(vals)), "test": float(np.nanmean(mg)), "seeds": len(members),
                         "test_stage": {s: float(np.nanmean(v)) for s, v in ms.items()},
                         "val_stage": {s: float(np.mean([cb.game_loss(preds[m]["val"], val, st_val == i)
                                                         for m in members])) for i, s in enumerate(STAGES)}}
    best = add_recovery(metrics)
    paired = {}
    if best:
        for m in sorted(metrics):
            if m == best or m == "constant":
                continue
            ga, sa = per_game[m]
            gb, sb = per_game[best]
            paired[f"{m} - {best}"] = {"overall": cb.board_bootstrap(ga - gb, test.board, draws=draws, seed=seed),
                                       **{s: cb.board_bootstrap(sa[s] - sb[s], test.board, draws=draws, seed=seed)
                                          for s in STAGES}}
    return {"metrics": metrics, "best_full": best, "paired": paired, "infos": infos, "cuts": list(data.cuts),
            "games": {s: data.split[s].games for s in SPLITS}, "rows": {s: int(len(data.split[s].y)) for s in SPLITS},
            "subsample": data.meta.get("subsample"), "players": data.meta["players"], "partial": data.meta["partial"],
            "draws": draws}


def add_recovery(metrics: dict) -> str | None:
    """Adds ``recovery`` = (L_vp_margin - L)/(L_vp_margin - L_best) in place; returns the best full model."""
    full = [m for m in FULL_REFS if m in metrics]
    if not full or "vp_margin" not in metrics:
        return None
    best = min(full, key=lambda m: metrics[m]["val"])
    lc, lb = metrics["vp_margin"]["test"], metrics[best]["test"]
    for m in metrics.values():
        m["recovery"] = (lc - m["test"]) / (lc - lb)
    return best


def _f(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def _ci(d):
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def method_table(m: dict, names: list[str]) -> str:
    rows = [[n, m[n]["seeds"], _f(m[n]["val"]), _f(m[n]["test"])] + [_f(m[n]["test_stage"][s]) for s in STAGES]
            + [_f(m[n].get("recovery"), 3)] for n in names if n in m]
    return cb._table(rows, ["method", "seeds", "val", "test", "early", "mid", "late", "recovery"])


def attention_table(att: dict) -> str:
    cats = [c for c in att["all"] if c not in ("rows", "null_token_share")]
    rows = []
    for c in cats:
        if att["all"][c]["per_token"] is None:
            continue
        rows.append([c] + [f"{att[s][c]['share']:.3f} / {_f(att[s][c]['per_token'], 2)} / "
                           f"{att[s][c]['tokens_per_row']:.1f}" for s in ("all",) + STAGES])
    rows.append(["null token (excluded above)"] + [f"{att[s]['null_token_share']:.3f}" for s in ("all",) + STAGES])
    return cb._table(rows, ["category", "all: share / per tok / n", "early", "mid", "late"])


def write_report(r: dict, out: Path, mode: str) -> None:
    m, infos = r["metrics"], r["infos"]
    flat, slots = infos.get("flat", {}), infos.get("slots", {})
    attn = [infos[t] for t in sorted(infos) if t.startswith("attn-")]
    cuts = r["cuts"]
    sub = r.get("subsample") or {}
    lines = [f"# State compression M1d: which state matters — {mode}", "",
             "**Development data, exploratory.** Initial-placement corpus (setup-only exploration, Builder play "
             f"after setup, {r['players']} players), re-walked into view tokens. Labels are Builder self-play wins.", "",
             f"- Games: {sub.get('games')} of {sub.get('of')} (whole-game subsample, seed {sub.get('seed')}); split "
             f"by board index % 10 (8 val, 9 test): games {r['games']}, rows {r['rows']}."
             + (" **PARTIAL corpus.**" if r["partial"] else ""),
             f"- Stages (row terciles of round on train): early round < {cuts[0]}, mid {cuts[0]}–{cuts[1] - 1}, "
             f"late ≥ {cuts[1]}.",
             f"- Recovery = (L_vp_margin − L)/(L_vp_margin − L_best); L_best = **{r['best_full']}** (best val among "
             f"{', '.join(FULL_REFS)}). Log loss per game, then over games; everything chosen on val, test scored once.",
             ""]
    if "flat_columns" in flat:
        lines.append(f"- Flat vector: {flat['flat_columns']['total']} fields, {flat['flat_columns']['varying']} vary "
                     "on train and are used.")
    if "hgb_flat" in flat:
        lines.append(f"- HGB: {flat['hgb_flat']['leaves']} leaves, {flat['hgb_flat']['iters']} iterations (val).")
    lines += ["", "## 1. Controls and full-state references", "",
              method_table(m, ["constant", "vp", "vp_margin", "logit_flat", "hgb_flat", "attn_full"]), "",
              "## 2. Access", "", "### L1 raw-field path (`l1refit` = L2 refit on the L1 support)", "",
              method_table(m, [f"{v}_k{k}" for k in KS_FIELDS for v in ("l1", "l1refit")]), ""]
    chosen = flat.get("l1", {}).get("chosen", {})
    for k in KS_FIELDS:
        c = chosen.get(f"l1refit_k{k}")
        if c:
            lines.append(f"- **k={k}** ({c['nnz']} fields): " + ", ".join(
                f"`{n}` {b:+.2f} [{family_of(n)}]" for n, b in c["coef"].items()))
    lines += ["", "### Greedy token-slot selection (logistic on the slot's varying fields)", ""]
    if slots:
        lines += [f"Selection on {slots['select_games']} train games, val-scored; refit on all train. Varying fields "
                  "per slot type: " + ", ".join(f"{t} {n} over {slots['slots_by_type'][t]} slots"
                                               for t, n in sorted(slots["varying_fields_by_type"].items())) + ".", "",
                  cb._table([[i + 1, n, slots["fields_per_slot"][n], _f(v)] for i, (n, v) in
                             enumerate(zip(slots["order_names"], slots["val_curve"]))], ["k", "added slot", "fields", "val"]),
                  "", method_table(m, [f"slots_k{k}" for k in KS_SLOTS]), ""]
    lines += ["## 3. Bandwidth (PLS)", "", method_table(m, [f"pls_d{d}" for d in DIMS]), ""]
    if flat.get("hgb_gain_all"):
        lines += ["## 4. Which fields: HGB split-gain share by field family", "",
                  cb._table([[f, f"{s:.3f}"] for f, s in family_shares(flat["hgb_gain_all"]).items()],
                            ["family", "gain share"]),
                  "", "Top 15 fields: " + ", ".join(f"`{n}` {g:.3f}" for n, g in flat["hgb_flat_top_gain"][:15]), ""]
    if attn:
        a = attn[0]
        lines += ["## 5. Set transformer pooling attention (val rows)", "",
                  f"1 seed; {a['params']} parameters; {a['full']['steps']} steps, best val @{a['full']['best_step']}, "
                  f"{a['full']['seconds'] / 60:.1f} min. `share` = fraction of pooling mass; `per tok` = one token's "
                  "mass relative to uniform (1.0 = average); `n` = tokens per row. Pooling mass is descriptive, not a "
                  "measure of a raw token's information (M1c: the encoder mixes information across tokens).", "",
                  attention_table(a["attention"]), "",
                  "Top attention slots (val mean mass): " + ", ".join(
                      f"{n} {v:.3f}" for n, v in a["top_attention_slots_val"][:10]), ""]
    lines += ["## Paired test differences vs the best full model (A − B; negative = A better)", "",
              cb._table([[n, _ci(d["overall"])] + [_ci(d[s]) for s in STAGES] for n, d in r["paired"].items()],
                        ["A − B", "overall", "early", "mid", "late"]), ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def report(out: Path, *, mode: str, draws: int, seed: int, log) -> dict:
    r = summarise(out, draws=draws, seed=seed)
    r["mode"] = mode
    (Path(out) / "report.json").write_text(json.dumps(r, indent=1, default=ct._jsonable))
    write_report(r, Path(out), mode)
    log(f"wrote {out}/report.json and REPORT.md")
    return r


# ====================================================================== cross-mode table

def load_base(m1c: Path) -> dict:
    """The M1c base report, re-expressed with the VP+margin control and best-val full-model recovery."""
    r = json.loads((Path(m1c) / "report.json").read_text())
    metrics = {k: dict(v) for k, v in r["metrics"].items()}
    best = add_recovery(metrics)
    flat = r["infos"].get("flat", {})
    attn = [r["infos"][t] for t in sorted(r["infos"]) if t.startswith("attn-")]
    return {"mode": "base (bbb, 3p)", "metrics": metrics, "best_full": best,
            "l1": flat.get("l1", {}).get("chosen", {}), "slots": r["infos"].get("slots", {}).get("order_names", []),
            "gain_top": flat.get("hgb_flat_top_gain") or [],
            "gain_family": family_shares(flat.get("hgb_flat_top_gain") or []), "gain_family_note": "top-25 fields only",
            "attention": [a["attention"] for a in attn]}


def load_mode(name: str, directory: Path) -> dict | None:
    path = Path(directory) / "report.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    flat = r["infos"].get("flat", {})
    attn = [r["infos"][t] for t in sorted(r["infos"]) if t.startswith("attn-")]
    return {"mode": name, "metrics": r["metrics"], "best_full": r["best_full"],
            "l1": flat.get("l1", {}).get("chosen", {}), "slots": r["infos"].get("slots", {}).get("order_names", []),
            "gain_top": flat.get("hgb_flat_top_gain") or [], "gain_family": family_shares(flat.get("hgb_gain_all", [])),
            "gain_family_note": "all fields", "attention": [a["attention"] for a in attn]}


COMPARE_METHODS = (["vp_margin", "logit_flat", "hgb_flat", "attn_full"] + [f"l1refit_k{k}" for k in KS_FIELDS]
                   + [f"slots_k{k}" for k in KS_SLOTS] + [f"pls_d{d}" for d in DIMS])
TYPE_ROWS = ("hex", "building", "player", "hand", "progress", "global")


def compare(base: dict, modes: list[tuple[str, dict | None]], out: Path) -> None:
    cols = [base] + [m for _, m in modes if m]
    pending = [n for n, m in modes if m is None]
    header = ["method"] + [c["mode"] for c in cols] + [f"{n} (pending)" for n in pending]

    def cell(c, method):
        x = c["metrics"].get(method)
        if x is None:
            return "—"
        return f"{x['test']:.4f} ({x['recovery']:.2f})" if "recovery" in x else f"{x['test']:.4f}"

    lines = ["# State compression M1d: which state matters, by mode", "",
             "**Exploratory, development data.** Test log loss (recovery in parentheses: (L_vp_margin − L)/"
             "(L_vp_margin − L_best), L_best = best-val full model among logit_flat / hgb_flat / attn_full). "
             "Base = M1c (A38 bbb, 3 players, 3600 games); modes = initial-placement corpora (4 players, setup-only "
             "exploration then Builder), each its own split, so absolute losses are not comparable across columns; "
             "recovery is.", "",
             "Per-mode details: `ck/REPORT.md`, `seafarers/REPORT.md`, `combined/REPORT.md`; base: `../m1c/REPORT.md`.",
             "", "## Loss and recovery", "",
             cb._table([[meth] + [cell(c, meth) for c in cols] + ["pending"] * len(pending) for meth in COMPARE_METHODS]
                       + [["best full (val)"] + [c["best_full"] or "—" for c in cols] + ["pending"] * len(pending)],
                       header), "",
             "## Fields picked by the L1 path at k = 8 (L2 refit support)", ""]
    for c in cols:
        ch = c["l1"].get("l1refit_k8")
        lines.append(f"- **{c['mode']}**: " + (", ".join(f"`{n}` ({family_of(n)})" for n in ch["fields"])
                                               if ch else "—"))
    lines += [f"- **{n}**: pending" for n in pending]
    lines += ["", "## Token slots picked by greedy selection (first 8, in order)", ""]
    for c in cols:
        lines.append(f"- **{c['mode']}**: " + ", ".join(c["slots"][:8]))
    lines += [f"- **{n}**: pending" for n in pending]
    families = []
    for c in cols:
        for f in c["gain_family"]:
            if f not in families:
                families.append(f)
    lines += ["", "## HGB split-gain share by field family", "",
              cb._table([[f] + [f"{c['gain_family'].get(f, 0):.3f}" for c in cols] + ["pending"] * len(pending)
                         for f in families], ["family"] + [f"{c['mode']} ({c['gain_family_note']})" for c in cols]
                        + [f"{n} (pending)" for n in pending]), "",
              "## Set-transformer pooling attention share by token type (val, mean over model seeds; all / early / mid / late)", ""]
    rows = []
    for t in TYPE_ROWS:
        row = [t]
        for c in cols:
            seeds = c["attention"]  # one attention block per model seed; shares are averaged over seeds
            key = f"type:{t}"
            if not seeds or key not in seeds[0]["all"] or not seeds[0]["all"][key]["tokens_per_row"]:
                row.append("—")
            else:
                row.append(" / ".join(f"{np.mean([a[s][key]['share'] for a in seeds]):.2f}"
                                      for s in ("all",) + STAGES))
        rows.append(row + ["pending"] * len(pending))
    lines += [cb._table(rows, ["token type"] + [c["mode"] for c in cols] + [f"{n} (pending)" for n in pending]), ""]
    Path(out).write_text("\n".join(lines) + "\n")


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--max-games", type=int, default=3000)
    p.add_argument("--allow-partial", action="store_true")
    f = sub.add_parser("flat")
    f.add_argument("--hgb-iters", type=int, default=300)
    f.add_argument("--leaves", default="15,63", help="HGB leaf grid (val-chosen)")
    f.add_argument("--l1-games", type=int, default=500)
    f.add_argument("--pls-games", type=int, default=1200)
    s = sub.add_parser("slots")
    s.add_argument("--select-games", type=int, default=500)
    a = sub.add_parser("attn")
    a.add_argument("--minutes", type=float, default=20.0)
    a.add_argument("--max-steps", type=int, default=20000)
    a.add_argument("--batch", type=int, default=512)
    a.add_argument("--sample", type=int, default=100_000, help="train rows for token normalisation stats")
    a.add_argument("--model-seed", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--mode", required=True)
    r.add_argument("--draws", type=int, default=1000)
    for q in (p, f, s, a, r):
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--seed", type=int, default=20261130)
    c = sub.add_parser("compare")
    c.add_argument("--base", type=Path, required=True, help="M1c output directory (report.json)")
    c.add_argument("--mode", action="append", default=[], help="NAME=DIR (pending if DIR has no report.json)")
    c.add_argument("--out", type=Path, required=True, help="markdown file")
    args = parser.parse_args(argv)
    if args.cmd == "compare":
        modes = [(spec.split("=", 1)[0], load_mode(*spec.split("=", 1))) for spec in args.mode]
        compare(load_base(args.base), modes, args.out)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    log = ct.Logger(args.out / f"run-{args.cmd}.log")
    if args.cmd == "prepare":
        prepare(args.tokens, args.out, max_games=args.max_games, seed=args.seed, allow_partial=args.allow_partial,
                log=log)
    elif args.cmd == "flat":
        stage_flat(args.out, seed=args.seed, hgb_iters=args.hgb_iters,
                   leaf_grid=tuple(int(x) for x in args.leaves.split(",")), l1_games=args.l1_games,
                   pls_games=args.pls_games, log=log)
    elif args.cmd == "slots":
        ct.stage_slots(args.out, train_games=None, select_games=args.select_games, seed=args.seed, log=log)
    elif args.cmd == "attn":
        stage_attn(args.out, seed=args.model_seed, minutes=args.minutes, max_steps=args.max_steps, batch=args.batch,
                   sample=args.sample, log=log)
    else:
        report(args.out, mode=args.mode, draws=args.draws, seed=args.seed, log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
