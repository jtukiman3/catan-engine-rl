"""Synthetic tests for scripts/compression/compression_modes.py (state-compression milestone 1d)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_modes as cm  # noqa: E402
from catan_engine import state_tokens as st  # noqa: E402

P = 4
SLOT_TYPES = ["hex"] * 4 + ["building"] * 6 + ["player"] * P + ["hand", "progress", "global"]
PLAYER0 = 10


def _layout():
    names, slot_names = [], []
    for i, kind in enumerate(SLOT_TYPES):
        slot = {"player": f"player.r{i - PLAYER0}", "hand": "hand", "progress": "progress",
                "global": "global"}.get(kind, f"{kind}.{i}")
        slot_names.append(slot)
        names += [f"{slot}.{f}" for f in st.FIELD_NAMES[kind]]
    return {"signature": [], "flat_names": names, "slot_names": slot_names, "slot_types": SLOT_TYPES,
            "max_tokens": len(SLOT_TYPES)}


def _write_corpus(directory: Path, games: int = 80, turns: int = 6, seed: int = 0) -> None:
    """4-player games: the winner's public VP and the global barbarian distance (for it) carry the signal."""
    rng = np.random.default_rng(seed)
    layout = _layout()
    (directory / "tokens").mkdir(parents=True)
    (directory / "layout.json").write_text(json.dumps(layout))
    widths = [len(st.FIELD_NAMES[k]) for k in SLOT_TYPES]
    starts = np.r_[0, np.cumsum(widths)]
    hand_vp = st.FIELD_INDEX["hand"]["true_vp"]
    pvp = st.FIELD_INDEX["player"]["public_vp"]
    chunk_files = []
    for c in range(0, games, 20):
        arrays = {k: [] for k in ("tokens", "types", "mask", "slots", "flat", "keys", "won")}
        manifest, offsets = [], [0]
        for g in range(c, min(c + 20, games)):
            winner = int(rng.integers(P))
            for turn in range(turns * P):
                for seat in range(P):
                    T = len(SLOT_TYPES)
                    present = [True] * T
                    for j in range(4, 10):
                        present[j] = rng.random() < 0.5
                    full = np.zeros((T, st.FEATURE_WIDTH), np.float32)
                    for j, kind in enumerate(SLOT_TYPES):
                        full[j, :widths[j]] = rng.normal(size=widths[j]) if present[j] else 0
                    for r in range(P):
                        target = (seat + r) % P
                        full[PLAYER0 + r, :P] = np.eye(P)[r]
                        full[PLAYER0 + r, pvp] = turn / P + (2.0 if target == winner else 0) + rng.normal()
                    full[PLAYER0 + P, hand_vp] = full[PLAYER0, pvp] + 0.5
                    kept = [j for j in range(T) if present[j]]
                    tk = np.zeros((T, st.FEATURE_WIDTH), np.float16)
                    ty = np.zeros(T, np.int8)
                    sl = np.full(T, -1, np.int16)
                    flat = np.zeros(starts[-1], np.float16)
                    for i, j in enumerate(kept):
                        tk[i], ty[i], sl[i] = full[j], st.TYPE_IDS[SLOT_TYPES[j]], j
                        flat[starts[j]:starts[j + 1]] = full[j, :widths[j]]
                    for name, value in zip(arrays, (tk, ty, ty > 0, sl, flat, (turn, seat, turn * P + seat,
                                                                               turn % P, g), float(seat == winner))):
                        arrays[name].append(value)
            offsets.append(offsets[-1] + turns * P * P)
            manifest.append({"task_id": f"b{g}", "board_index": g, "seed": 1000 + g, "winner": winner,
                             "turns": turns * P})
        name = f"chunk-b{c}.npz"
        np.savez(directory / "tokens" / name, offsets=np.array(offsets),
                 **{k: np.asarray(v, dtype=np.float32 if k == "won" else None) for k, v in arrays.items()})
        (directory / "tokens" / name).with_suffix(".json").write_text(json.dumps({"games": manifest}))
        chunk_files.append(name)
    (directory / "extract.json").write_text(json.dumps({"status": "completed", "extracted": games, "games": games,
                                                        "chunk_files": chunk_files}))


def test_family_of():
    assert cm.family_of("global.barbarian_distance") == "barbarians"
    assert cm.family_of("player.r1.improve_science") == "city improvements / metropolis"
    assert cm.family_of("hand.com_paper") == "commodities"
    assert cm.family_of("player.r0.ships") == "ships / longest route"
    assert cm.family_of("hex.h_q0_r2.pirate") == "pirate"
    assert cm.family_of("bld.r0.00.knight_level") == "knights / defender"
    assert cm.family_of("hand.true_vp") == "VP (true/public/buildings)"
    assert cm.family_of("hand.settled_islands") == "islands"
    assert cm.family_of("player.r2.played_knights") == "dev cards / army"


def test_add_recovery_uses_best_val_full_model():
    m = {"vp_margin": {"test": 0.6, "val": 0.6}, "logit_flat": {"test": 0.5, "val": 0.52},
         "hgb_flat": {"test": 0.45, "val": 0.53}, "l1refit_k4": {"test": 0.55, "val": 0.56}}
    assert cm.add_recovery(m) == "logit_flat"
    assert m["logit_flat"]["recovery"] == pytest.approx(1.0)
    assert m["l1refit_k4"]["recovery"] == pytest.approx(0.5)
    assert m["hgb_flat"]["recovery"] == pytest.approx(1.5)


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    corpus, out = tmp_path / "corpus", tmp_path / "out"
    _write_corpus(corpus)
    quiet = lambda m: None  # noqa: E731
    meta = cm.prepare(corpus, out, max_games=60, seed=0, log=quiet)
    assert len(meta["games"]) == 60 and meta["players"] == P and meta["rows"] == 60 * 6 * P * P
    assert meta["subsample"] == {"games": 60, "of": 80, "seed": 0}
    again = cm.prepare(corpus, tmp_path / "again", max_games=60, seed=0, log=quiet)
    assert [g["task_id"] for g in again["games"]] == [g["task_id"] for g in meta["games"]]
    game = np.load(out / "cache" / "game.npy")
    keys = np.load(out / "cache" / "keys.npy")
    board = np.array([g["board_index"] for g in meta["games"]])
    assert np.array_equal(keys[:, 4], board[game])  # rows stay with their game
    cm.stage_flat(out, seed=0, hgb_iters=25, leaf_grid=(7,), l1_games=None, pls_games=None, log=quiet)
    cm.ct.stage_slots(out, train_games=None, select_games=None, seed=0, log=quiet)
    cm.stage_attn(out, seed=0, minutes=0.2, max_steps=40, batch=64, sample=2000, log=quiet)
    r = cm.report(out, mode="synthetic", draws=50, seed=0, log=quiet)
    m = r["metrics"]
    for name in ("vp", "vp_margin", "logit_flat", "hgb_flat", "attn_full", "pls_d2", "pls_d8", "slots_k2",
                 "l1refit_k4"):
        assert name in m, name
    assert "pls_d4" not in m and "dynamic_k4" not in m
    assert m["vp_margin"]["test"] < m["constant"]["test"]
    assert r["best_full"] in cm.FULL_REFS and m[r["best_full"]]["recovery"] == pytest.approx(1.0)
    att = r["infos"]["attn-s0"]["attention"]
    assert att["all"]["type:progress"]["tokens_per_row"] == pytest.approx(1.0)
    assert r["infos"]["flat"]["hgb_gain_all"]
    assert (out / "REPORT.md").read_text().startswith("# State compression M1d")
    # cross-mode table with a pending mode, against a minimal base report in M1c's format
    base = tmp_path / "m1c"
    base.mkdir()
    (base / "report.json").write_text(json.dumps({"metrics": m, "infos": {
        "flat": {"l1": r["infos"]["flat"]["l1"], "hgb_flat_top_gain": r["infos"]["flat"]["hgb_flat_top_gain"]},
        "slots": r["infos"]["slots"], "attn-s0": r["infos"]["attn-s0"]}}))
    table = tmp_path / "REPORT.md"
    cm.main(["compare", "--base", str(base), "--mode", f"ck={out}", "--mode", f"seafarers={tmp_path / 'none'}",
             "--out", str(table)])
    text = table.read_text()
    assert "seafarers (pending)" in text and "| vp_margin |" in text
