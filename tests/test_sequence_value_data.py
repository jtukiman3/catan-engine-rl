"""Extraction over an experiment directory: chunked, resumable, split by board, label-consistent."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sequence_value_data as svd  # noqa: E402
from catan_engine import experiments as ex  # noqa: E402
from catan_engine import sequence_rows as sr  # noqa: E402


def spec(name="seqval-test", count=3, lineup=("weighted", "weighted", "random")):
    return {"name": name, "question": "rows?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                      "domestic_trade": False, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": count, "seed": 20261008}, "dice_per_board": 1,
            "lineup": list(lineup), "seating": "all_rotations", "backend": "python", "workers": None,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ex.HOME_ENV, str(tmp_path_factory.mktemp("home")))
        directory = tmp_path_factory.mktemp("exp") / "seqval-test"
        ex.run(spec(), directory, workers=3)
    return directory


def test_split_of_follows_the_board_rule():
    assert [svd.split_of("seqval-bbb", i) for i in range(10)] == ["train"] * 8 + ["val", "test"]
    assert svd.split_of("seqval-bbb", 19) == "test" and svd.split_of("seqval-bbb", 28) == "val"
    assert all(svd.split_of("seqval-bwr", i) == "test" for i in range(30))


def test_extract_writes_chunks_and_is_resumable(experiment, tmp_path):
    out = tmp_path / "rows"
    first = svd.extract_experiment(experiment, out, workers=2, chunk=4)
    assert first["games"] == 9 and first["extracted"] == 9 and first["chunks_written"] == 3
    chunks = sorted((out / "rows").glob("chunk-*.npz"))
    assert len(chunks) == 3 and all(c.with_suffix(".json").exists() for c in chunks)
    second = svd.extract_experiment(experiment, out, workers=2, chunk=4)
    assert second["chunks_written"] == 0 and second["extracted"] == 9
    summary = json.loads((out / "extract.json").read_text())
    assert summary["extractor_version"] == 1 and summary["feature_version"] == 2
    assert set(summary["outcomes"]) <= {"completed", "truncated", "error", "mismatch"}


def test_loaded_dataset_is_consistent_with_the_stored_games(experiment, tmp_path):
    out = tmp_path / "rows"
    svd.extract_experiment(experiment, out, workers=2, chunk=4)
    data = svd.load_rows(out)
    rows = {row["task_id"]: row for row in ex._read_rows(experiment)}
    assert data.players == 3 and data.features.shape[1] == 56 and data.names[0] == "vp"
    assert len(data.games) == sum(1 for r in rows.values() if r["outcome"] == "completed")
    for index, game in enumerate(data.games):
        stored = rows[game["task_id"]]
        assert game["winner"] == stored["winner"] and game["final_vp"] == stored["true_scores"]
        assert game["seats"] == stored["seats"] and game["policy_hashes"] == stored["policy_hashes"]
        assert game["split"] == svd.split_of(game["spec"], game["board_index"])
        mask = data.game_id == index
        assert mask.sum() > 0
        seats = data.keys[mask, 1]
        assert np.array_equal(data.won[mask], (seats == stored["winner"]).astype(np.float32))
    # exactly one winner row per turn start
    assert data.won.sum() == len(np.unique(np.stack([data.game_id, data.keys[:, 0]], 1), axis=0))
