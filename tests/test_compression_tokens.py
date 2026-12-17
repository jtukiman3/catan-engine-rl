"""Synthetic tests for scripts/compression/compression_tokens.py (state-compression milestone 1c)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_tokens as ct  # noqa: E402
from catan_engine import state_tokens as st  # noqa: E402

SLOT_TYPES = ["hex"] * 4 + ["building"] * 6 + ["player"] * 3 + ["hand", "global"]


def _layout():
    names, slot_names = [], []
    for i, kind in enumerate(SLOT_TYPES):
        slot = f"{kind}.{i}"
        slot_names.append(slot)
        names += [f"{slot}.{f}" for f in st.FIELD_NAMES[kind]]
    return {"signature": [], "flat_names": names, "slot_names": slot_names, "slot_types": SLOT_TYPES,
            "max_tokens": len(SLOT_TYPES)}


def _game(rng, board: int, turns: int = 10):
    """One synthetic 3-player game: the winner's player token has a higher public_vp; hex 0's pips are noise."""
    winner = int(rng.integers(3))
    F = st.FEATURE_WIDTH
    rows = []
    for turn in range(turns):
        for seat in range(3):
            present = [True] * len(SLOT_TYPES)
            for j in range(4, 10):
                present[j] = rng.random() < 0.6
            tokens = np.zeros((len(SLOT_TYPES), F), np.float32)
            for j, kind in enumerate(SLOT_TYPES):
                if present[j]:
                    tokens[j, :len(st.FIELD_NAMES[kind])] = rng.normal(size=len(st.FIELD_NAMES[kind]))
            for r in range(3):  # player token r: relative seat r
                target = (seat + r) % 3
                tokens[10 + r, st.FIELD_INDEX["player"]["public_vp"]] = (turn / 3 + (2.0 if target == winner else 0)
                                                                         + rng.normal())
                tokens[10 + r, :3] = 0
                tokens[10 + r, r] = 1.0
            rows.append((tokens, present, (turn, seat, turn * 3 + seat, turn % 3, board), float(seat == winner)))
    return winner, rows


def _write_corpus(directory: Path, games: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    layout = _layout()
    (directory / "tokens").mkdir(parents=True)
    (directory / "layout.json").write_text(json.dumps(layout))
    widths = [len(st.FIELD_NAMES[k]) for k in SLOT_TYPES]
    starts = np.r_[0, np.cumsum(widths)]
    chunk_files = []
    for c in range(0, games, 20):
        arrays = {k: [] for k in ("tokens", "types", "mask", "slots", "flat", "keys", "won")}
        manifest_games, offsets = [], [0]
        for g in range(c, min(c + 20, games)):
            winner, rows = _game(rng, board=g)
            for tokens, present, keys, won in rows:
                kept = [j for j in range(len(SLOT_TYPES)) if present[j]]
                T = len(SLOT_TYPES)
                tk = np.zeros((T, st.FEATURE_WIDTH), np.float16)
                ty = np.zeros(T, np.int8)
                sl = np.full(T, -1, np.int16)
                flat = np.zeros(starts[-1], np.float16)
                for i, j in enumerate(kept):
                    tk[i], ty[i], sl[i] = tokens[j], st.TYPE_IDS[SLOT_TYPES[j]], j
                    flat[starts[j]:starts[j + 1]] = tokens[j, :widths[j]]
                for name, value in zip(("tokens", "types", "mask", "slots", "flat", "keys", "won"),
                                       (tk, ty, ty > 0, sl, flat, keys, won)):
                    arrays[name].append(value)
            offsets.append(offsets[-1] + len(rows))
            manifest_games.append({"task_id": f"g{g}", "board_index": g, "winner": winner, "turns": 30})
        name = f"chunk-g{c}.npz"
        np.savez(directory / "tokens" / name, offsets=np.array(offsets),
                 **{k: np.asarray(v, dtype=np.float32 if k == "won" else None) for k, v in arrays.items()})
        (directory / "tokens" / name).with_suffix(".json").write_text(json.dumps({"games": manifest_games}))
        chunk_files.append(name)
    (directory / "extract.json").write_text(json.dumps({"status": "completed", "extracted": games, "games": games,
                                                        "chunk_files": chunk_files}))


def test_split_and_pickers():
    assert ct.split_of_board(np.array([0, 8, 9, 18, 19, 27])).tolist() == [0, 1, 2, 1, 2, 0]
    slots = np.array([[0, 3, 5, 7, -1], [1, 5, 6, -1, -1]])
    assert ct.pick_slots(slots, [5, 7, 1], 3).tolist() == [[2, 3, -1], [0, 1, -1]]
    types = np.array([[1, 1, 2, 0], [3, 0, 0, 0]])
    att = np.array([[0.1, 0.2, 0.5, 0.1, 0.9], [0.0, 0.3, 0.2, 0.2, 0.2]])  # column 0 = null token
    assert ct.topk_by_score(att, types, 2).tolist() == [[1, 0], [0, -1]]
    picked = ct.pick_random(types, 2, np.random.default_rng(0))
    assert set(picked[0]) <= {0, 1, 2} and len(set(picked[0])) == 2 and picked[1].tolist() == [0, -1]


def test_logistic_lbfgs_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2)).astype(np.float32)
    y = (rng.random(20000) < ct.cb.sigmoid(0.5 + 1.5 * X[:, 0] - X[:, 1])).astype(float)
    beta = ct.fit_logistic_lbfgs(X, y, np.ones(20000), lam=0.0)
    assert np.allclose(beta, [0.5, 1.5, -1.0], atol=0.08)


def test_set_model_ignores_padding():
    torch.manual_seed(0)
    model = ct.make_set_model(torch, st.FEATURE_WIDTH, dropout=0.0).eval()
    x = torch.randn(2, 5, st.FEATURE_WIDTH)
    types = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 3, 0, 0]])
    mask = types > 0
    x2 = x.clone()
    x2[1, 3:] = 99.0  # padding content must not matter
    with torch.no_grad():
        a, att = model(x, types, mask)
        b, _ = model(x2, types, mask)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)))
    assert float(att[:, :, 4:].abs().max()) == 0.0


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    corpus, out = tmp_path / "corpus", tmp_path / "out"
    _write_corpus(corpus)
    meta = ct.prepare(corpus, None, out, log=lambda m: None)
    assert meta["rows"] == 60 * 30 and meta["width"] <= len(SLOT_TYPES)
    quiet = lambda m: None  # noqa: E731
    ct.stage_slots(out, train_games=None, select_games=None, seed=0, log=quiet)
    slots = json.loads((out / "info-slots.json").read_text())
    assert slots["order"][0] in (10, 11, 12)  # a player slot carries the label signal
    ct.stage_flat(out, train_games=None, seed=0, mlp_steps=30, hgb_iters=25, l1_games=None, pls_games=None,
                  log=quiet)
    ct.stage_attn(out, seed=0, data_seed=0, train_games=None, minutes=0.2, max_steps=40, finetune_steps=12,
                  batch=64, log=quiet)
    result = ct.report(out, draws=50, seed=0, log=quiet)
    m = result["metrics"]
    for name in ("hgb_flat", "logit_flat", "mlp_flat", "attn_full", "slots_k2", "pls_d2", "bottleneck_d2",
                 "dynamic_k4", "static_greedy_k4", "static_attn_k4", "random_k4", "l1refit_k4"):
        assert name in m, name
    assert m["logit_flat"]["test"] < m["constant"]["test"]
    assert "dynamic_k4 - static_greedy_k4" in result["paired"]
    assert (out / "REPORT.md").read_text().startswith("# State compression M1c")
