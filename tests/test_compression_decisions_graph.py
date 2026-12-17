"""scripts/compression/compression_decisions_graph.py (state-compression G2) on a tiny real bank."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_decisions as cd  # noqa: E402
import compression_decisions_graph as cg2  # noqa: E402
from catan_engine import decision_bank as db  # noqa: E402

GRAPH_MODELS = ROOT.parent / "g1" / "models"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("bank")
    game = db.play_game(0)
    for entry in game["positions"][:2]:
        db.save_position(db.build_position(entry, game["replay"], continuations=2, draws=2),
                         root / "positions" / f"{entry['position_id']}.npz")
    (root / "games.jsonl").write_text(json.dumps(game) + "\n")
    return cd.load_bank(root)


def _stub(views, seat):
    """A deterministic stand-in for score_views (a function of the serialized view)."""
    return np.asarray([len(json.dumps(v, sort_keys=True)) % 997 / 997.0 for v in views])


def test_views_mirror_m2b_projection(tiny):
    bank, info = tiny
    for p in bank:
        replay = info["replays"][p["meta"]["game_index"]]
        entries, counts = cg2.afterstate_views(p, replay)
        q, counts_m2b = cd.project_position(p, replay)
        assert counts == counts_m2b
        offered = np.flatnonzero(np.asarray(p["meta"]["choice"])[p["arrays"]["after_candidate"]])
        assert sorted(e["row"] for e in entries) == offered.tolist()
        for e in entries:
            assert np.array_equal(e["projected_flat"], q["arrays"]["after_flat"][e["row"]])
            assert e["projected"]["you"]["id"] == p["meta"]["mover"]
            if p["meta"]["candidates"][e["candidate"]]["type"] == "end_turn":
                assert e["projected"] is e["as_is"]


def test_scores_and_evaluation(tiny):
    bank, info = tiny
    gs = [cg2.graph_scores(p, cg2.afterstate_views(p, info["replays"][p["meta"]["game_index"]])[0], _stub)
          for p in bank]
    for p, s in zip(bank, gs):
        choice = np.asarray(p["meta"]["choice"])
        for arm in cg2.ARMS:
            assert np.all(np.isneginf(s[arm][~choice])) and np.all(np.isfinite(s[arm][choice]))
    scores = {f"graph|{a}": [s[a] for s in gs] for a in cg2.ARMS}
    for o in cg2.OTHERS:
        for a in cg2.ARMS:
            scores[f"{o}|{a}"] = [s["as_is"] for s in gs]
    res = cg2.evaluate(bank, scores, tol=1e-6, rounds=50, m2b_ref=None)
    assert res["results"]["builder"]["win_diff_vs_builder"] == 0
    pair = res["paired"]["graph|as_is - pls_d2_56|as_is"]
    assert pair["diff"] == 0 and pair["agree"] == 1.0


def test_tie_average_uses_tolerance(tiny):
    bank, _ = tiny
    p = bank[0]
    v = db.candidate_values(p)
    s = np.where(p["meta"]["choice"], 0.0, -np.inf)
    win, _ = cg2.tie_values([p], [s], 1e-6)
    assert win[0] == pytest.approx(v[np.asarray(p["meta"]["choice"])].mean())


@pytest.mark.skipif(not list(GRAPH_MODELS.glob("graph-s*.pt")), reason="G1 graph models not available")
def test_real_model_end_turn_and_roads(tiny):
    import compression_graph as cg
    bank, info = tiny
    for p in bank:
        entries, _ = cg2.afterstate_views(p, info["replays"][p["meta"]["game_index"]])
        s = cg2.graph_scores(p, entries, cg.score_views)
        cands = p["meta"]["candidates"]
        end = [i for i, a in enumerate(cands) if a["type"] == "end_turn" and p["meta"]["choice"][i]]
        assert s["as_is"][end[0]] == pytest.approx(s["projected"][end[0]], abs=1e-6)  # same view, other batch slot
        roads = [i for i, a in enumerate(cands) if a["type"] == "build_route" and p["meta"]["choice"][i]]
        if len(roads) >= 2:
            assert len(set(s["as_is"][roads].tolist())) > 1
