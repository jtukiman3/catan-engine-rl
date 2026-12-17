#!/usr/bin/env python3
"""State-compression milestone 2b: judge compressed value models by the DECISIONS they make.

Each frozen value model (trained on bbb turn-start rows in M1a/M1c) scores every
model-pickable candidate of every decision-bank position by its mover-view afterstate
(a development purchase: the weighted mean over its stored determinized draws) and
picks the argmax. ``decision_bank.evaluate_picks`` then gives, per model, the paired
win difference against Builder's own pick with a 95% bootstrap CI over positions
(primary), the VP-margin difference, oracle regret and top-1 agreement (descriptive)
and agreement with Builder. Also reported: end_turn pick rates, results split by the
picked candidate type, and the spread of oracle values within positions.

Out-of-distribution caveat (spec revision item 6): the models were trained on
turn-start rows (phase ``roll``), the candidates are mid-turn afterstates (phase
``action``, the mover is current), except end_turn, whose afterstate IS a turn-start
row. Extra arm ``projected``: every candidate's afterstate is re-derived from the bank's
replay, the mover then ends its turn in the engine (deterministic: no dice until the
next seat rolls), and the mover's view at the next seat's turn start is encoded. The
re-derived unprojected afterstates are checked bit-for-bit against the stored ones.
Builder's extra candidates are never offered to models; their stored afterstates are
not used.

    python scripts/compression_decisions.py --m1a M1A --m1c M1C --out OUT --bank BANK [--bank BANK2 ...]

Models are fitted once into ``OUT/models`` (refitted on the M1c cache: same bbb rows,
same train split, same settings) and loaded on later runs. A bank still being built is
read up to its finished positions (files are written atomically); without its
``bank.json`` manifest the report is labelled PARTIAL.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402

from catan_engine import decision_bank as db  # noqa: E402

SEED = 20261130
ATTN_SEEDS = (0, 1)
TYPES = db.CANDIDATE_TYPES
# name -> description, in report order
MODELS = {
    "vp_margin": "logistic on vp + vp_margin (weak control)",
    "logit_56": "logistic on all Builder-56",
    "hgb_56": "HistGradientBoosting on all Builder-56 (15 leaves, 300 iterations, M1c setting)",
    "static_k8_56": "logistic on the M1a static forward-selection k=8 Builder-56 subset",
    "pls_d2_56": "PLS d=2 on Builder-56 -> logistic",
    "pls_d8_56": "PLS d=8 on Builder-56 -> logistic",
    "l1refit_k8_raw": "L2 logistic refit on the M1c L1-path k=8 raw flat fields",
    "slots_k4_logit": "logistic on the varying fields of the M1c greedy k=4 token slots",
    "slots_k4_attn": "set transformer fine-tuned on the greedy k=4 slots only (2 seeds, probabilities averaged)",
    "attn_full": "full set transformer, all tokens (M1c seeds 0 and 1, probabilities averaged)",
}
ARMS = ("as_is", "projected")


class Logger:
    def __init__(self, path: Path | None):
        self.file = path.open("a") if path else None

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()


# ====================================================================== frozen models

class LinearModel:
    """p = sigmoid(beta0 + beta . z), z = standardised input columns, optionally projected (PLS)."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.source = spec["input"]                       # "b56" or "flat"
        self.idx = np.asarray(spec["index"], dtype=np.int64)
        self.mean = np.asarray(spec["mean"], dtype=np.float64)
        self.std = np.asarray(spec["std"], dtype=np.float64)
        self.beta = np.asarray(spec["beta"], dtype=np.float64)
        self.center = None if spec.get("center") is None else np.asarray(spec["center"], dtype=np.float64)
        self.rotation = None if spec.get("rotation") is None else np.asarray(spec["rotation"], dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=np.float64)[:, self.idx] - self.mean) / self.std
        if self.rotation is not None:
            z = (z - self.center) @ self.rotation
        return z

    def predict(self, rows: dict) -> np.ndarray:
        return cb.sigmoid(self.beta[0] + self.transform(rows[self.source]) @ self.beta[1:])


class HGBModel:
    def __init__(self, model, mean: np.ndarray, std: np.ndarray):
        self.model, self.mean, self.std = model, mean, std

    def predict(self, rows: dict) -> np.ndarray:
        # The exact training transform: float32 data, float32 statistics, as ``Data.matrix`` applies them.
        X = (np.asarray(rows["b56"], dtype=np.float32) - self.mean) / self.std
        return self.model.predict_proba(X)[:, 1]


class SetModels:
    """Set transformer(s) on (optionally slot-restricted) tokens; probabilities averaged over seeds."""

    def __init__(self, torch, members: list[tuple], slots: list[int] | None):
        self.torch, self.members, self.slots = torch, members, slots  # members: (model, mean, std)

    def inputs(self, rows: dict, mean: np.ndarray, std: np.ndarray):
        torch = self.torch
        tk = np.asarray(rows["tokens"], dtype=np.float32)
        ty = np.asarray(rows["types"]).astype(np.int64)
        if self.slots is not None:
            import compression_tokens as ct
            pick = ct.pick_slots(np.asarray(rows["slots"]), self.slots, len(self.slots))
            safe = np.maximum(pick, 0)
            tk = np.take_along_axis(tk, safe[:, :, None], 1)
            ty = np.where(pick >= 0, np.take_along_axis(ty, safe, 1), 0)
        t = torch.from_numpy(ty)
        x = (torch.from_numpy(tk) - torch.from_numpy(mean)[t]) / torch.from_numpy(std)[t]
        mask = t > 0
        return x * mask[:, :, None], t, mask

    def predict(self, rows: dict) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for model, mean, std in self.members:
                x, t, m = self.inputs(rows, mean, std)
                out.append(self.torch.sigmoid(model(x, t, m)[0]).double().numpy())
        return np.mean(out, 0)


def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    return torch


def _column_stats(data, idx: np.ndarray, cols: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """float32 [len(idx), len(cols)] of the raw flat columns (memmapped reads in row chunks)."""
    flat = data.arrays["flat"]
    out = np.empty((len(idx), len(cols)), np.float32)
    for start in range(0, len(idx), chunk):
        out[start:start + chunk] = np.asarray(flat[idx[start:start + chunk]], dtype=np.float32)[:, cols]
    return out


def _standardise(train: np.ndarray, *others: np.ndarray):
    mean = train.mean(0, dtype=np.float64)
    std = train.std(0, dtype=np.float64)
    std[std == 0] = 1.0
    return mean, std, [(x - mean) / std for x in (train,) + others]


def fit_models(m1a: Path, m1c: Path, models_dir: Path, *, finetune_steps: int, batch: int, log,
               refit: bool = False) -> dict:
    """Fit every model missing from ``models_dir`` (all of them with ``refit``); returns the manifest."""
    import compression_tokens as ct
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = models_dir / "manifest.json"
    manifest = {} if refit or not manifest_path.exists() else json.loads(manifest_path.read_text())
    linear_saved = json.loads((models_dir / "linear.json").read_text()) if (models_dir / "linear.json").exists() else {}
    artifacts = {"hgb_56": ["hgb_56.pkl"],
                 "attn_full": [f"{x}_s{s}.{e}" for s in ATTN_SEEDS for x, e in (("attn_full", "pt"), ("token_norm", "npz"))],
                 "slots_k4_attn": [f"{x}_s{s}.{e}" for s in ATTN_SEEDS
                                   for x, e in (("slots_k4_attn", "pt"), ("token_norm", "npz"))]}
    missing = [m for m in MODELS if m not in manifest.get("models", {})
               or (m in artifacts and not all((models_dir / a).exists() for a in artifacts[m]))
               or (m not in artifacts and m not in linear_saved)]
    if not missing:
        log(f"all {len(MODELS)} models already in {models_dir}")
        return manifest
    log(f"fitting {missing}")
    data = ct.Data(m1c, seed=SEED)
    meta = data.meta
    tr, va = data.split["train"], data.split["val"]
    w = cb.game_weights(tr.g, tr.games)
    manifest.setdefault("models", {})
    manifest["source"] = {"m1a": str(m1a), "m1c": str(m1c), "rows": meta["builder_dir"],
                          "split": "board % 10: 8 val, 9 test, else train (A38)",
                          "train_rows": int(len(tr.y)), "val_rows": int(len(va.y))}
    linear = json.loads((models_dir / "linear.json").read_text()) if (models_dir / "linear.json").exists() else {}

    def record(name: str, val_pred: np.ndarray, reference: float | None, extra: dict | None = None):
        if name in linear:  # the backing artifact is written before the manifest marks the model complete
            (models_dir / "linear.json").write_text(json.dumps(linear))
        manifest["models"][name] = {"description": MODELS[name], "val_loss": cb.game_loss(val_pred, va),
                                    "m1_val_loss": reference, **(extra or {})}
        log(f"{name}: val {manifest['models'][name]['val_loss']:.5f} (M1 reported {reference})")
        manifest_path.write_text(json.dumps(manifest, indent=1))

    names56 = meta["b56_names"]
    m1a_report = json.loads((m1a / "report.json").read_text())
    m1a_val = {k: v["val"] for k, v in m1a_report["metrics"].items()}
    flat_info = {}
    for tag in ("flat", "flat2", "flat3"):  # later tags replace earlier ones (as in M1c's report)
        path = m1c / f"info-{tag}.json"
        if path.exists():
            flat_info.update(json.loads(path.read_text()))

    if any(m in missing for m in ("vp_margin", "logit_56", "hgb_56", "static_k8_56", "pls_d2_56", "pls_d8_56")):
        B = data.matrix("b56")  # standardised with train mean/std (as M1a/M1c)
        raw_train = np.asarray(data.arrays["b56"][data.rows["train"]], dtype=np.float64)
        mean56, std56 = raw_train.mean(0), raw_train.std(0)
        std56[std56 == 0] = 1.0
        del raw_train
        Btr, Bva = B["train"].astype(np.float64), B["val"].astype(np.float64)
        subsets = {"vp_margin": ["vp", "vp_margin"], "logit_56": names56,
                   "static_k8_56": m1a_report["static"]["order"][:8]}
        refs = {"vp_margin": m1a_val.get("vp_margin"), "logit_56": m1a_val.get("logit_full"),
                "static_k8_56": m1a_val.get("static_k8")}
        for name, cols in subsets.items():
            if name not in missing:
                continue
            idx = [names56.index(c) for c in cols]
            beta = cb.fit_logistic(cb.design(Btr, idx), tr.y, w, lam=1e-4)
            linear[name] = {"input": "b56", "columns": cols, "index": idx, "mean": mean56[idx].tolist(),
                            "std": std56[idx].tolist(), "beta": beta.tolist()}
            record(name, cb.predict_logistic(Bva, idx, beta), refs[name])
        if "pls_d2_56" in missing or "pls_d8_56" in missing:
            rot = cb.pls_rotations(Btr, tr.y, w, 8)
            center = (w[:, None] * Btr).sum(0) / w.sum()
            for d in (2, 8):
                name = f"pls_d{d}_56"
                if name not in missing:
                    continue
                R = rot[d - 1]
                Ztr, Zva = (Btr - center) @ R, (Bva - center) @ R
                beta = cb.fit_logistic(cb.design(Ztr, list(range(d))), tr.y, w, lam=1e-4)
                linear[name] = {"input": "b56", "columns": names56, "index": list(range(len(names56))),
                                "mean": mean56.tolist(), "std": std56.tolist(), "beta": beta.tolist(),
                                "center": center.tolist(), "rotation": R.tolist()}
                record(name, cb.predict_logistic(Zva, list(range(d)), beta), m1a_val.get(f"pls_d{d}"))
        (models_dir / "linear.json").write_text(json.dumps(linear))
        if "hgb_56" in missing:
            from sklearn.ensemble import HistGradientBoostingClassifier
            setting = flat_info.get("hgb_56", {"leaves": 15, "iters": 300})
            t0 = time.time()
            model = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=int(setting["iters"]),
                                                   max_leaf_nodes=int(setting["leaves"]), min_samples_leaf=100,
                                                   l2_regularization=1.0, early_stopping=False, random_state=SEED)
            model.fit(B["train"], tr.y.astype(int), sample_weight=w)
            raw32 = np.asarray(data.arrays["b56"][data.rows["train"]], dtype=np.float32)
            mean32 = raw32.mean(0, dtype=np.float64).astype(np.float32)  # as Data.matrix computes them
            std32 = raw32.std(0, dtype=np.float64).astype(np.float32)
            std32[std32 == 0] = 1.0
            del raw32
            with (models_dir / "hgb_56.pkl").open("wb") as f:
                pickle.dump({"model": model, "mean": mean32, "std": std32}, f)
            check = HGBModel(model, mean32, std32).predict({"b56": np.asarray(data.arrays["b56"][data.rows["val"][:5000]])})
            if not np.array_equal(check, model.predict_proba(B["val"][:5000])[:, 1]):
                raise AssertionError("HGB scoring transform differs from the training transform")
            record("hgb_56", model.predict_proba(B["val"])[:, 1], setting.get("val_loss"),
                   {"leaves": int(setting["leaves"]), "iters": int(setting["iters"]),
                    "seconds": round(time.time() - t0, 1)})
        del B, Btr, Bva

    slots_info = json.loads((m1c / "info-slots.json").read_text())
    greedy4 = [int(j) for j in slots_info["order"][:4]]
    if "l1refit_k8_raw" in missing or "slots_k4_logit" in missing:
        flat_names = meta["flat_names"]
        widths = [ct._slot_width(t) for t in meta["slot_types"]]
        offsets = np.r_[[0], np.cumsum(widths)]
        l1_fields = flat_info["l1"]["chosen"]["l1refit_k8"]["fields"]
        l1_cols = np.asarray([flat_names.index(f) for f in l1_fields])
        slot_cols = np.concatenate([np.arange(offsets[j], offsets[j + 1]) for j in greedy4])
        cols = np.unique(np.r_[l1_cols, slot_cols])
        t0 = time.time()
        Xtr, Xva = (_column_stats(data, data.rows[s], cols) for s in ("train", "val"))
        log(f"read {len(cols)} flat columns for train/val in {time.time() - t0:.0f}s")
        pos = {c: i for i, c in enumerate(cols)}
        if "l1refit_k8_raw" in missing:
            sel = [pos[c] for c in l1_cols]
            mean, std, (Ztr, Zva) = _standardise(Xtr[:, sel].astype(np.float64), Xva[:, sel].astype(np.float64))
            beta = cb.fit_logistic(cb.design(Ztr, list(range(len(sel)))), tr.y, w, lam=1e-4)
            linear["l1refit_k8_raw"] = {"input": "flat", "columns": l1_fields, "index": l1_cols.tolist(),
                                        "mean": mean.tolist(), "std": std.tolist(), "beta": beta.tolist()}
            record("l1refit_k8_raw", cb.predict_logistic(Zva, list(range(len(sel))), beta),
                   flat_info["l1"]["chosen"]["l1refit_k8"]["val"])
        if "slots_k4_logit" in missing:
            sel_all = [pos[c] for c in slot_cols]
            varying = [i for i in sel_all if Xtr[:, i].max() > Xtr[:, i].min()]
            mean, std, (Ztr, Zva) = _standardise(Xtr[:, varying].astype(np.float64), Xva[:, varying].astype(np.float64))
            beta = ct.fit_logistic_lbfgs(Ztr.astype(np.float32), tr.y, w, lam=1e-4)
            fields = [flat_names[cols[i]] for i in varying]
            linear["slots_k4_logit"] = {"input": "flat", "columns": fields, "index": [int(cols[i]) for i in varying],
                                        "mean": mean.tolist(), "std": std.tolist(), "beta": beta.tolist(),
                                        "slots": [meta["slot_names"][j] for j in greedy4]}
            m1c_report = m1c / "report.json"
            reference = (json.loads(m1c_report.read_text())["metrics"].get("slots_k4", {}).get("val")
                         if m1c_report.exists() else None)
            record("slots_k4_logit", ct.logistic_predict(Zva.astype(np.float32), beta), reference,
                   {"fields": len(fields)})
        (models_dir / "linear.json").write_text(json.dumps(linear))
        del Xtr, Xva

    if "attn_full" in missing or "slots_k4_attn" in missing:
        torch = _torch()
        rows = data.rows
        y = torch.from_numpy(tr.y.astype(np.float32))
        full_vals, slot_vals = [], []
        for seed in ATTN_SEEDS:
            torch.manual_seed(seed)
            batches = ct.TokenBatches(torch, data, seed=seed)  # same normalisation sample as M1c (seeded)
            np.savez(models_dir / f"token_norm_s{seed}.npz", mean=batches.mean, std=batches.std)
            model = ct.make_set_model(torch, batches.F)
            state = torch.load(m1c / f"attn-s{seed}.pt")
            model.load_state_dict(state)
            model.eval()
            torch.save(state, models_dir / f"attn_full_s{seed}.pt")
            if "attn_full" in missing:
                full_vals.append(ct.predict_set(torch, model, batches, rows["val"]))
                log(f"attn_full s{seed}: val {cb.game_loss(full_vals[-1], va):.5f}")
            if "slots_k4_attn" in missing:
                fixed = {s: ct.pick_slots(np.asarray(data.arrays["slots"][rows[s]]), greedy4, 4) for s in ("train", "val")}

                def batch_fn(idx, rng, fixed=fixed, model=model, batches=batches):
                    x, t, m = batches.get(rows["train"][idx], fixed["train"][idx])
                    return model(x, t, m)[0], y[torch.from_numpy(idx)]

                fit = ct.train_torch(model, batch_fn, len(tr.y),
                                     lambda fixed=fixed, model=model, batches=batches: ct.predict_set(
                                         torch, model, batches, rows["val"], fixed["val"]),
                                     va, steps=finetune_steps, lr=3e-4, batch=batch, seed=seed + 7,
                                     eval_every=max(finetune_steps // 6, 1), weights=w, log=log,
                                     label=f"slots_k4_attn s{seed}")
                torch.save(model.state_dict(), models_dir / f"slots_k4_attn_s{seed}.pt")
                slot_vals.append(ct.predict_set(torch, model, batches, rows["val"], fixed["val"]))
                manifest.setdefault("finetune", {})[f"s{seed}"] = fit
        attn_info = [json.loads((m1c / f"info-attn-s{s}.json").read_text()) for s in ATTN_SEEDS]
        if full_vals:
            record("attn_full", np.mean(full_vals, 0), float(np.mean([a["full"]["val_loss"] for a in attn_info])),
                   {"note": "M1 reference = mean of the seeds' val losses; here the val loss of the averaged probability"})
        if slot_vals:
            refs = [a["retention"].get(f"static_greedy_k4@s{s}", {}).get("val_loss") for a, s in zip(attn_info, ATTN_SEEDS)]
            record("slots_k4_attn", np.mean(slot_vals, 0), float(np.mean(refs)) if all(refs) else None,
                   {"slots": [meta["slot_names"][j] for j in greedy4], "finetune_steps": finetune_steps})
    manifest["flat_names_signature"] = _signature(meta["flat_names"])
    manifest["b56_names"] = names56
    manifest["slot_names"] = meta["slot_names"]
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def _signature(names: list[str]) -> str:
    import hashlib
    return hashlib.sha256("|".join(names).encode()).hexdigest()[:16]


def load_models(models_dir: Path, manifest: dict) -> dict:
    import compression_tokens as ct
    linear = json.loads((models_dir / "linear.json").read_text())
    models = {name: LinearModel(spec) for name, spec in linear.items() if name in MODELS}
    with (models_dir / "hgb_56.pkl").open("rb") as f:
        h = pickle.load(f)
    models["hgb_56"] = HGBModel(h["model"], np.asarray(h["mean"], np.float32), np.asarray(h["std"], np.float32))
    torch = _torch()
    greedy4 = [manifest["slot_names"].index(s) for s in manifest["models"]["slots_k4_attn"]["slots"]]
    for name, prefix, slots in (("attn_full", "attn_full", None), ("slots_k4_attn", "slots_k4_attn", greedy4)):
        members = []
        for seed in ATTN_SEEDS:
            norm = np.load(models_dir / f"token_norm_s{seed}.npz")
            model = ct.make_set_model(torch, norm["mean"].shape[1])
            model.load_state_dict(torch.load(models_dir / f"{prefix}_s{seed}.pt"))
            model.eval()
            members.append((model, norm["mean"].astype(np.float32), norm["std"].astype(np.float32)))
        models[name] = SetModels(torch, members, slots)
    missing = [m for m in MODELS if m not in models]
    if missing:
        raise SystemExit(f"models missing from {models_dir}: {missing}")
    return {m: models[m] for m in MODELS}


# ====================================================================== bank + end-of-turn projection

def load_bank(directory: Path) -> tuple[list[dict], dict]:
    """Finished positions only (``db.load_bank``: the manifest's list, or every non-temporary file)."""
    complete = (directory / "bank.json").exists()
    bank = db.load_bank(directory)
    for p in bank:
        C, n = p["arrays"]["won"].shape
        if C != len(p["meta"]["candidates"]) or n != p["meta"]["continuations"]:
            raise SystemExit(f"{p['meta']['position_id']}: value table shape {C}x{n} disagrees with its meta")
    replays = {}
    with (directory / "games.jsonl").open() as f:
        for line in f:
            game = json.loads(line)
            replays[game["game_index"]] = game["replay"]
    return bank, {"directory": str(directory), "complete": complete, "positions": len(bank), "replays": replays,
                  "continuations": sorted({p["meta"]["continuations"] for p in bank})}


def project_position(position: dict, replay: dict) -> tuple[dict, Counter]:
    """A copy of ``position`` whose choice candidates' afterstates are encoded after the mover ends its turn.

    The unprojected afterstates are re-derived first and must equal the stored ones exactly.
    Candidates that end the game (or after which end_turn is not legal) keep their afterstate.
    """
    meta, arrays = position["meta"], position["arrays"]
    env = db.env_at(replay, meta["step"])
    mover = meta["mover"]
    if env.actor != mover or not db.own_main_decision(env):
        raise AssertionError(f"{meta['position_id']}: replay is not at the mover's decision")
    layout = db.st.Layout.from_view(env.observe(mover)["view"])
    position_seed = db.seed_of("position", meta["position_id"])
    keys = ("tokens", "types", "mask", "slots", "flat", "b56")
    new = {k: arrays[f"after_{k}"].copy() for k in keys}
    counts = Counter()
    for c, action in enumerate(meta["candidates"]):
        if not meta["choice"][c]:
            continue
        rows = np.flatnonzero(arrays["after_candidate"] == c)
        if action["type"] == "buy_development":
            envs = []
            for m in range(meta["draws"]):
                e = db.determinize(env, mover, db.seed_of("draw", position_seed, m))
                e.step(mover, dict(action))
                envs.append(e)
        else:
            e = db.fork_env(env)
            e.step(mover, dict(action))
            envs = [e]
        if len(envs) != len(rows):
            raise AssertionError(f"{meta['position_id']} candidate {c}: {len(envs)} afterstates, {len(rows)} stored")
        for r, e in zip(rows, envs):
            again = db.encode_mover(e, mover, layout)
            if not (np.array_equal(again["flat"], arrays["after_flat"][r])
                    and np.array_equal(again["b56"], arrays["after_b56"][r])):
                raise AssertionError(f"{meta['position_id']} candidate {c}: re-derived afterstate differs from the bank")
            if action["type"] == "end_turn":
                counts["end_turn (already a turn start)"] += 1
                continue
            if e.actor is None:
                counts["game over (kept)"] += 1
                continue
            legal = e.actor == mover and any(a["type"] == "end_turn" for a in e.observe(mover)["action_templates"])
            if not legal:
                counts["end_turn not legal (kept)"] += 1
                continue
            e.step(mover, {"type": "end_turn"})
            projected = db.encode_mover(e, mover, layout)
            for k in keys:
                new[k][r] = projected[k]
            counts["projected"] += 1
    out_arrays = dict(arrays)
    out_arrays.update({f"after_{k}": v for k, v in new.items()})
    return {"meta": meta, "arrays": out_arrays}, counts


# ====================================================================== evaluation

def candidate_type(position: dict, c: int) -> str:
    return position["meta"]["candidates"][c]["type"]


def model_scores(bank: list[dict], model) -> list[np.ndarray]:
    value = db.mean_over_rows(model.predict)
    return [db.score_candidates(p, value) for p in bank]


def by_type(bank: list[dict], picks: list[int]) -> dict:
    """Per picked candidate type: count, mean paired win diff vs Builder, mean oracle regret."""
    values = [db.candidate_values(p) for p in bank]
    out = {}
    for t in TYPES + ("other",):
        idx = [i for i, c in enumerate(picks) if (candidate_type(bank[i], c) if candidate_type(bank[i], c) in TYPES
                                                  else "other") == t]
        if not idx:
            continue
        diff = [values[i][picks[i]] - values[i][bank[i]["meta"]["builder_index"]] for i in idx]
        regret = [np.max(np.where(bank[i]["meta"]["choice"], values[i], -np.inf)) - values[i][picks[i]] for i in idx]
        out[t] = {"n": len(idx), "win_diff": float(np.mean(diff)), "regret": float(np.mean(regret))}
    return out


def oracle_spread(bank: list[dict]) -> dict:
    """How much is at stake per position, and how often the best offered candidate clearly beats Builder's pick.

    'Clearly' = the paired per-continuation difference (best − Builder's pick) has mean > 2 SE.
    The best is selected on the same noisy means, so this is biased upward (descriptive only)."""
    ranges, gaps, clear, n_choice, se_cand = [], [], [], [], []
    for p in bank:
        won = p["arrays"]["won"].astype(np.float64)
        v = won.mean(1)
        choice = np.asarray(p["meta"]["choice"])
        b = p["meta"]["builder_index"]
        vc = np.where(choice, v, -np.inf)
        best = int(np.argmax(vc))
        ranges.append(float(v[choice].max() - v[choice].min()))
        gaps.append(float(v[best] - v[b]))
        d = won[best] - won[b]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf
        clear.append(bool(d.mean() > 2 * se) if se > 0 else bool(d.mean() > 0))
        n_choice.append(int(choice.sum()))
        se_cand.append(float(np.mean(np.sqrt(v * (1 - v) / won.shape[1]))))
    gaps, ranges = np.asarray(gaps), np.asarray(ranges)
    builder_types = Counter(candidate_type(p, p["meta"]["builder_index"]) for p in bank)
    oracle_types = Counter(candidate_type(p, int(np.argmax(np.where(p["meta"]["choice"], db.candidate_values(p), -np.inf))))
                           for p in bank)
    return {"positions": len(bank), "mean_choice_candidates": float(np.mean(n_choice)),
            "builder_extra": float(np.mean([p["meta"]["builder_extra"] for p in bank])),
            "range_mean": float(ranges.mean()), "range_median": float(np.median(ranges)),
            "best_minus_builder_mean": float(gaps.mean()), "best_minus_builder_median": float(np.median(gaps)),
            "best_minus_builder_gt_0.05": float((gaps > 0.05).mean()), "best_minus_builder_gt_0.10": float((gaps > 0.10).mean()),
            "builder_is_best": float(np.mean(gaps <= 0)), "best_clearly_better": float(np.mean(clear)),
            "mean_candidate_se": float(np.mean(se_cand)),
            "builder_pick_types": dict(builder_types), "oracle_best_types": dict(oracle_types)}


def random_expected(bank: list[dict]) -> dict:
    """Uniform random choice among the offered candidates, in expectation (no sampling)."""
    diffs, margins = [], []
    for p in bank:
        v, m = db.candidate_values(p), p["arrays"]["margin"].astype(np.float64).mean(1)
        choice, b = np.asarray(p["meta"]["choice"]), p["meta"]["builder_index"]
        diffs.append(v[choice].mean() - v[b])
        margins.append(m[choice].mean() - m[b])
    return {"win_diff_vs_builder": float(np.mean(diffs)), "margin_diff_vs_builder": float(np.mean(margins))}


def tied_set(scores: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Offered candidates whose score equals the maximum (extras have -inf and never qualify)."""
    return np.flatnonzero(scores >= scores.max() - tol)


def tie_average(bank: list[dict], scores: list[np.ndarray], *, rounds: int) -> dict:
    """Δwin / Δmargin vs Builder with ties broken uniformly at random, in expectation.

    The encoders do not represent individual road edges, so several road candidates often get the
    same score; first-index tie-breaking then picks the first road in canonical order, which is arbitrary."""
    win, margin = [], []
    for p, s in zip(bank, scores):
        tied = tied_set(s)
        v, m = db.candidate_values(p), p["arrays"]["margin"].astype(np.float64).mean(1)
        b = p["meta"]["builder_index"]
        win.append(v[tied].mean() - v[b])
        margin.append(m[tied].mean() - m[b])
    win = np.asarray(win)
    return {"tie_avg_win_diff": float(win.mean()), "tie_avg_ci95": db._bootstrap_ci(win, rounds, 0),
            "tie_avg_margin_diff": float(np.mean(margin))}


def evaluate(bank: list[dict], projected: list[dict], models: dict, *, rounds: int, log) -> dict:
    picks: dict[str, list[int]] = {"builder": [p["meta"]["builder_index"] for p in bank]}
    extra: dict[str, dict] = {}
    for name, model in models.items():
        for arm, positions in (("as_is", bank), ("projected", projected)):
            t0 = time.time()
            scores = model_scores(positions, model)
            chosen = [int(np.argmax(s)) for s in scores]
            key = f"{name}|{arm}"
            picks[key] = chosen
            ties = sum(int(len(tied_set(s)) > 1) for s in scores)
            extra[key] = {**tie_average(bank, scores, rounds=rounds),
                          "end_turn_rate": float(np.mean([candidate_type(p, c) == "end_turn" for p, c in zip(bank, chosen)])),
                          "ties": ties, "by_type": by_type(bank, chosen),
                          "pick_types": dict(Counter(candidate_type(p, c) for p, c in zip(bank, chosen)))}
            log(f"{key}: scored in {time.time() - t0:.1f}s, end_turn {extra[key]['end_turn_rate']:.2f}")
    always_end = []
    for p in bank:
        offered = [c for c, (a, ok) in enumerate(zip(p["meta"]["candidates"], p["meta"]["choice"]))
                   if ok and a["type"] == "end_turn"]
        always_end.append(offered[0] if offered else next(c for c, ok in enumerate(p["meta"]["choice"]) if ok))
    picks["always_end_turn"] = always_end
    extra["always_end_turn"] = {"end_turn_rate": float(np.mean([candidate_type(p, c) == "end_turn"
                                                                 for p, c in zip(bank, always_end)])),
                                "ties": 0, "by_type": by_type(bank, always_end), "pick_types": {}}
    report = db.evaluate_picks(bank, picks, rounds=rounds, seed=0)
    for key, value in extra.items():
        report[key].update(value)
    report["builder"].update({"end_turn_rate": float(np.mean([candidate_type(p, p["meta"]["builder_index"]) == "end_turn"
                                                              for p in bank])),
                              "ties": 0, "by_type": by_type(bank, picks["builder"])})
    return {"results": report, "random_expected": random_expected(bank), "spread": oracle_spread(bank)}


# ====================================================================== report

def _f(x, digits=3, sign=True):
    if x is None:
        return "—"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def _ci(r):
    if r["ci95"] is None:
        return _f(r["win_diff_vs_builder"])
    return f"{r['win_diff_vs_builder']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"


def bank_section(label: str, info: dict, res: dict) -> list[str]:
    r = res["results"]
    spread = res["spread"]
    header = ["model", "arm", "Δwin vs Builder [95% CI]", "Δmargin", "tie-avg Δwin [95% CI]", "oracle regret", "top-1 oracle",
              "agree Builder", "end_turn picks", "tied max"]
    rows = []
    for name in ["builder"] + list(MODELS) + ["always_end_turn"]:
        arms = [None] if name in ("builder", "always_end_turn") else ARMS
        for arm in arms:
            key = name if arm is None else f"{name}|{arm}"
            x = r[key]
            tie = "—" if "tie_avg_win_diff" not in x else _ci({"win_diff_vs_builder": x["tie_avg_win_diff"],
                                                                "ci95": x["tie_avg_ci95"]})
            rows.append([name, arm or "—", _ci(x), _f(x["margin_diff_vs_builder"], 2), tie,
                         _f(x["oracle_regret"], 3, False),
                         _f(x["agree_oracle"], 2, False), _f(x["agree_builder"], 2, False),
                         _f(x["end_turn_rate"], 2, False), x["ties"]])
    rnd = res["random_expected"]
    rows.append(["random (expected)", "—", _f(rnd["win_diff_vs_builder"]), _f(rnd["margin_diff_vs_builder"], 2),
                 "—", "—", "—", "—", "—", "—"])
    lines = [f"## {label}", "",
             f"`{info['directory']}`: **{info['positions']} positions** "
             f"({'complete bank' if info['complete'] else 'PARTIAL: finished positions only, no bank.json yet'}), "
             f"{', '.join(map(str, info['continuations']))} paired continuations per candidate.",
             f"Projection: {dict(info['projection'])}.", "",
             cb._table(rows, header), "",
             "### Picks by candidate type (n picks: mean Δwin vs Builder / mean oracle regret)", ""]
    trows = []
    for name in ["builder"] + list(MODELS) + ["always_end_turn"]:
        arms = [None] if name in ("builder", "always_end_turn") else ARMS
        for arm in arms:
            key = name if arm is None else f"{name}|{arm}"
            bt = r[key]["by_type"]
            trows.append([name, arm or "—"] + [
                f"{bt[t]['n']}: {bt[t]['win_diff']:+.3f} / {bt[t]['regret']:.3f}" if t in bt else "—"
                for t in TYPES + ("other",)])
    lines += [cb._table(trows, ["model", "arm"] + list(TYPES) + ["other (Builder extra)"]), "",
              "### Oracle spread within positions (descriptive; the max over noisy means is biased upward)", "",
              f"- Offered candidates per position: {spread['mean_choice_candidates']:.1f} on average; Builder's pick "
              f"was an extra (not offered to models) in {spread['builder_extra']:.0%} of positions.",
              f"- Range of candidate win values (max − min over offered): mean {spread['range_mean']:.3f}, median "
              f"{spread['range_median']:.3f}. Mean per-candidate SE {spread['mean_candidate_se']:.3f}.",
              f"- Best offered − Builder's pick: mean {spread['best_minus_builder_mean']:+.3f}, median "
              f"{spread['best_minus_builder_median']:+.3f}; > 0.05 in {spread['best_minus_builder_gt_0.05']:.0%}, "
              f"> 0.10 in {spread['best_minus_builder_gt_0.10']:.0%}; Builder's pick is the best in "
              f"{spread['builder_is_best']:.0%}.",
              f"- Best offered candidate CLEARLY better than Builder's pick (paired mean > 2 SE over continuations): "
              f"{spread['best_clearly_better']:.0%} of positions.",
              f"- Builder's pick types: {spread['builder_pick_types']}; oracle-best types: {spread['oracle_best_types']}.",
              ""]
    return lines


def write_report(out: Path, banks: list[dict], manifest: dict, command: str, rounds: int) -> None:
    primary = banks[0]
    partial = not primary["info"]["complete"]
    title = "# State compression M2b: decisions of compressed value models (base bbb)"
    lines = [title + (" — PARTIAL" if partial else ""), ""]
    if partial:
        lines += [f"**PARTIAL: {primary['info']['positions']} of the planned 100 positions of "
                  f"`{primary['info']['directory']}` were finished when this ran.** Rerun when the bank is done "
                  "(its log ends with `=== BANK DONE`):", "", "```", command, "```", ""]
    lines += ["**Development data, exploratory.** Value models trained on A38 seqval-bbb turn-start rows "
              "(M1a/M1c settings, bbb train split by board); positions are Builder self-play on fresh boards "
              "(decision bank, `decision_bank.py`).", "",
              "- Each model scores the mover-view afterstate of every OFFERED candidate (Builder's appended extra "
              "candidates are never offered and their stored afterstates are not used); a development purchase "
              "is the weighted mean of its probability over the stored determinized draws. Pick = argmax "
              "(first index on ties, in the bank's canonical order = sorted JSON action keys: roads (whose "
              "`edge` key sorts first) < build_city < build_settlement < buy_development < end_turn).",
              "- Primary: `Δwin` = mean paired win-rate difference, the model's pick minus Builder's own pick, "
              "both valued on the same paired continuations; 95% bootstrap CI over positions "
              f"(`decision_bank.evaluate_picks`, {rounds} resamples). Positions come two per game, so the CI is "
              "somewhat optimistic. `Δmargin` = mean final VP margin difference. Oracle regret and top-1 "
              "agreement are descriptive only.",
              "- **Ties.** `tied max` = positions where several offered candidates share the top score. The "
              "token/flat encodings carry no per-edge road field (only counts, route length and building "
              "slots), so different roads often encode identically and first-index tie-breaking then takes the "
              "first road in canonical order, an arbitrary choice that the primary column inherits. "
              "`tie-avg Δwin` breaks ties uniformly at random, in expectation (same bootstrap); read it "
              "alongside the primary column. Candidate-type splits use the first-index pick.",
              "- Arms: `as_is` = the stored mid-turn afterstate; `projected` = the same afterstate after the mover "
              "ends its turn in the engine (the mover's view at the next seat's turn start, phase `roll`, as in "
              "training). end_turn's afterstate is a turn start in both arms. Re-derived unprojected afterstates "
              "matched the stored ones exactly for every offered candidate.",
              "- References: `builder` (0 by construction), `always_end_turn`, `random (expected)` = uniform "
              "choice among offered candidates, computed exactly.", "",
              "## Frozen models (refit on the M1c cache; val = bbb val split, game-averaged log loss)", ""]
    mrows = []
    for name, desc in MODELS.items():
        m = manifest["models"][name]
        mrows.append([name, desc, _f(m["val_loss"], 4, False), _f(m.get("m1_val_loss"), 4, False)])
    lines += [cb._table(mrows, ["model", "what", "val (refit)", "val (M1 report)"]), ""]
    for bank in banks:
        lines += bank_section(bank["label"], bank["info"], bank["result"])
    lines += ["## Caveats", "",
              "- **Out of distribution (spec item 6).** The models were trained on turn-start rows only. The as_is "
              "candidates are mid-turn afterstates (phase `action`, the mover current, resources already spent), "
              "while end_turn's afterstate is a turn-start row, so end_turn is scored in-distribution and the "
              "others are not. The projected arm removes the phase/current-player mismatch but still values the "
              "position before the next seats act; it does not make the models afterstate-trained.",
              "- Labels are V^Builder from Builder self-play; the comparison is against Builder's own choice with "
              "Builder continuations, which favours Builder-like picks.",
              "- Candidate values are means of 64 (smoke: 16) paired continuations (binomial SE per candidate "
              "in each bank section; pairing makes differences tighter than that), comparable to many gaps "
              "between candidates, so oracle quantities are noisy and biased upward.",
              "- Base game only, 3 players, no domestic trade; roads capped at 6 per position (sampled by "
              "position seed).",
              "- The set transformers are the M1c seeds 0 and 1 (probabilities averaged); the k=4-slot "
              f"transformer was re-fine-tuned here with M1c's recipe "
              f"({manifest['models']['slots_k4_attn'].get('finetune_steps', '?')} steps from the full model), not "
              "bit-identical to M1c's.", "",
              "## Rerun", "", "```", command, "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bank", type=Path, action="append", required=True,
                        help="decision bank directory (repeatable; the first is the primary)")
    parser.add_argument("--m1a", type=Path, required=True, help="M1a output (report.json: static order)")
    parser.add_argument("--m1c", type=Path, required=True, help="M1c output (cache/, info-*.json, attn-s*.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refit", action="store_true", help="refit every model even if saved")
    parser.add_argument("--finetune-steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2000, help="bootstrap resamples")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log = Logger(args.out / "run.log")
    command = "python scripts/compression_decisions.py " + " ".join(
        [f"--bank {b}" for b in args.bank] + [f"--m1a {args.m1a}", f"--m1c {args.m1c}", f"--out {args.out}"]
        + [f"--{k} {v}" for k, v, d in (("rounds", args.rounds, 2000), ("finetune-steps", args.finetune_steps, 1000),
                                        ("batch", args.batch, 512)) if v != d])
    models_dir = args.out / "models"
    manifest = fit_models(args.m1a, args.m1c, models_dir, finetune_steps=args.finetune_steps, batch=args.batch,
                          log=log, refit=args.refit)
    models = load_models(models_dir, manifest)
    banks = []
    for directory in args.bank:
        bank, info = load_bank(directory)
        if not bank:
            log(f"{directory}: no finished positions, skipped")
            continue
        for p in bank:
            if p["meta"]["flat_names_signature"] != manifest["flat_names_signature"]:
                raise SystemExit(f"{p['meta']['position_id']}: token layout differs from the models' corpus")
        t0 = time.time()
        projected, counts = [], Counter()
        for p in bank:
            q, c = project_position(p, info["replays"][p["meta"]["game_index"]])
            projected.append(q)
            counts.update(c)
        info["projection"] = counts
        log(f"{directory}: {len(bank)} positions (complete={info['complete']}), projected in {time.time() - t0:.0f}s: "
            f"{dict(counts)}")
        result = evaluate(bank, projected, models, rounds=args.rounds, log=log)
        info.pop("replays")
        banks.append({"label": directory.name, "info": info, "result": result})
    if not banks:
        raise SystemExit("no positions in any bank")
    (args.out / "report.json").write_text(json.dumps(
        {"command": command, "banks": [{"label": b["label"], "info": {**b["info"], "projection": dict(b["info"]["projection"])},
                                        "result": b["result"]} for b in banks],
         "models": manifest["models"]}, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    write_report(args.out, banks, manifest, command, args.rounds)
    log(f"wrote {args.out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
