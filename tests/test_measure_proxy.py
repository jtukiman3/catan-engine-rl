"""measure proxy: AUC helper, checkpoint snapshots and an end-to-end synthetic run."""
from __future__ import annotations

import gzip
import json

import numpy as np

from catan_engine.measure import proxy


def test_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    score = rng.integers(0, 5, 200).astype(float)
    y = (rng.random(200) < 0.3).astype(int)
    pos, neg = score[y == 1], score[y == 0]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert abs(proxy._auc(score, y) - brute) < 1e-12


def test_snapshot_falls_back_to_last_round():
    rounds = [{"round": 1, "vp": 2}, {"round": 2, "vp": 3}]
    assert proxy._snapshot(rounds, 2) == (rounds[1], False)
    assert proxy._snapshot(rounds, 9) == (rounds[1], True)


def _write_run(path, games, ck):
    path.mkdir()
    (path / "spec.json").write_text(json.dumps({"name": "synthetic", "rules": {"players": 3, "cities_knights": ck}}))
    with gzip.open(path / "games.jsonl.gz", "wt") as h:
        for g in games:
            h.write(json.dumps(g) + "\n")


def _game(i, rng, ck):
    n = 3
    vps = rng.integers(2, 6, n)
    winner = int(np.argmax(vps + rng.normal(0, 0.8, n)))  # VP at the checkpoint predicts the winner
    seats = []
    for s in range(n):
        rounds = [{"round": r, "vp": int(2 + (vps[s] - 2) * r / 10), "cities": int(r > 5), "settlements": 2,
                   "income": {"BRICK": 0.1, "ORE": 0.05 * s}} for r in range(1, 12)]
        seats.append({"rounds": rounds, "cards": {"improvement_value": {}}})
    attacks = [{"turn": 20, "losers": [int(np.argmin(vps))]}] if ck else []
    return {"task_id": f"t{i}", "board_seed": i // 3, "winner": winner, "seats": ["a", "b", "c"], "turns": 60,
            "outcome": "completed",
            "stats": {"seats": seats, "game": {"placements": [{"pick": p, "seat": p % n} for p in range(6)],
                                               "barbarian_attacks": attacks}}}


def test_proxy_end_to_end_base_and_ck(tmp_path):
    rng = np.random.default_rng(1)
    for ck in (False, True):
        run_dir = tmp_path / f"run{int(ck)}"
        _write_run(run_dir, [_game(i, rng, ck) for i in range(150)], ck)
        r = proxy.proxy_check([run_dir], out=tmp_path / f"out{int(ck)}", draws=50)
        a = r["runs"][0]
        assert a["games"] == 150 and a["seat_games"] == 450
        late = a["checkpoints"]["R10"]["models"]["vp"]
        assert late["oof_gain_millinats"] > 0 and late["auc"] > 0.6  # informative feature is picked up
        assert set(a["checkpoints"]) == ({"setup", "post_a1", "R6", "R10"} if ck else {"setup", "R8", "R10"})
        assert "| R10 |" in (tmp_path / f"out{int(ck)}" / "PROXY.md").read_text()
