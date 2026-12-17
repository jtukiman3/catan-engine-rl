"""Models for the sequence value experiment: fair training loop, masked GRU, synthetic sanity checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
import sequence_value_data as svd  # noqa: E402
import sequence_value_models as svm  # noqa: E402
from catan_engine import sequence_rows as sr  # noqa: E402


def synthetic(games: int, *, history_matters: bool, seed: int, players: int = 3, noise: float = 0.75) -> svd.Dataset:
    """Per-game sequences whose win label depends on a snapshot feature, optionally through its history.

    Snapshot rule: the seat with the largest 'vp' at the final row wins. History rule: the seat whose
    'vp' grew the most over the game wins, but 'vp' at each row carries N(0, noise) noise, so only the
    path reveals the slope well (one row's signal-to-noise is about sqrt(rows / 3) times worse).
    """
    rng = np.random.default_rng(seed)
    names = list(sr.SNAPSHOT_FEATURES)
    vp = names.index("vp")
    feats, keys, gid, won, meta = [], [], [], [], []
    for g in range(games):
        length = int(rng.integers(12, 40))
        slopes = rng.normal(size=players)
        rows = np.zeros((length * players, 56), np.float32)
        k = np.zeros((length * players, 4), np.int32)
        for t in range(length):
            for s in range(players):
                i = t * players + s
                signal = slopes[s] * t / length
                rows[i, vp] = signal + (rng.normal(scale=noise) if history_matters else 0.0)
                rows[i, 1:] = rng.normal(size=55)
                k[i] = (t, s, t * players + s, t % players)
        winner = int(np.argmax(slopes)) if history_matters else int(np.argmax(rows[(length - 1) * players:, vp]))
        feats.append(rows); keys.append(k); gid.append(np.full(len(rows), g, np.int32))
        won.append((k[:, 1] == winner).astype(np.float32))
        split = "val" if g % 10 == 8 else "test" if g % 10 == 9 else "train"
        meta.append({"spec": "synthetic", "task_id": f"g{g}", "board_index": g, "rotation": 0, "split": split,
                     "winner": winner, "final_vp": [0] * players, "turns": length * players,
                     "seats": ["x"] * players, "policy_hashes": ["x"] * players})
    n = sum(len(f) for f in feats)
    return svd.Dataset(names=names, features=np.concatenate(feats), keys=np.concatenate(keys),
                       game_id=np.concatenate(gid), won=np.concatenate(won),
                       production=np.zeros((n, 5), np.int16), losses=np.zeros(n, np.int16), games=meta, players=players)


def held_out_loss(fitted, data, traj):
    p = svm.predict(fitted, data, traj)
    per_game = svm.game_log_loss(p, data.won, data.game_id)
    test = np.array([i for i, g in enumerate(data.games) if g["split"] == "test"])
    return float(per_game[test].mean())


def test_game_log_loss_weights_games_equally():
    p = np.array([0.9, 0.9, 0.9, 0.9, 0.1])
    y = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    gid = np.array([0, 0, 0, 0, 1])
    per_game = svm.game_log_loss(p, y, gid)
    assert per_game.shape == (2,)
    assert per_game[0] == pytest.approx(-np.log(0.9)) and per_game[1] == pytest.approx(-np.log(0.1))


def test_model_inputs_have_the_documented_widths():
    data = synthetic(4, history_matters=False, seed=0)
    traj = svd.trajectory_features(data)
    widths = {name: svm.model_inputs(name, data, traj).shape[1] for name in svm.MODELS if name != "constant"}
    assert widths == {"vp_only": 2, "linear": 56, "linear_traj": 76, "mlp_traj": 76, "gru": 56}


def test_training_is_deterministic_and_round_trips_through_disk(tmp_path):
    data = synthetic(60, history_matters=False, seed=1)
    traj = svd.trajectory_features(data)
    a = svm.train("linear", data, traj, seed=3, epochs=3)
    b = svm.train("linear", data, traj, seed=3, epochs=3)
    assert np.array_equal(svm.predict(a, data, traj), svm.predict(b, data, traj))
    svm.save(a, tmp_path / "linear.pt")
    c = svm.load(tmp_path / "linear.pt")
    assert np.array_equal(svm.predict(a, data, traj), svm.predict(c, data, traj))


def test_gru_padding_does_not_change_predictions():
    data = synthetic(12, history_matters=False, seed=2)
    traj = svd.trajectory_features(data)
    fitted = svm.train("gru", data, traj, seed=0, epochs=2, hidden=8)
    full = svm.predict(fitted, data, traj)
    # predicting one game alone (no padding) must equal its rows inside the padded batch
    for g in range(3):
        mask = data.game_id == g
        sub = svd.Dataset(names=data.names, features=data.features[mask], keys=data.keys[mask],
                          game_id=np.zeros(mask.sum(), np.int32), won=data.won[mask],
                          production=data.production[mask], losses=data.losses[mask], games=[data.games[g]], players=3)
        alone = svm.predict(fitted, sub, svd.trajectory_features(sub))
        assert np.allclose(alone, full[mask], atol=1e-5)


def test_models_recover_a_snapshot_rule_and_the_gru_recovers_a_history_rule():
    snap = synthetic(400, history_matters=False, seed=10)
    hist = synthetic(400, history_matters=True, seed=11)
    results = {}
    for label, data in (("snap", snap), ("hist", hist)):
        traj = svd.trajectory_features(data)
        for name in ("constant", "linear", "gru"):
            # 320 training games give 10 Adam steps per epoch, so this needs more epochs than the real run
            fitted = svm.train(name, data, traj, seed=0, epochs=60, hidden=32, patience=8)
            results[label, name] = held_out_loss(fitted, data, traj)
    # the snapshot rule: linear already beats constant clearly
    assert results["snap", "linear"] < results["snap", "constant"] - 0.05
    # the history rule: the GRU beats the snapshot linear model clearly
    assert results["hist", "gru"] < results["hist", "linear"] - 0.03


def test_save_keeps_metadata_and_never_leaves_a_broken_checkpoint(tmp_path):
    data = synthetic(20, history_matters=False, seed=4)
    traj = svd.trajectory_features(data)
    fitted = svm.train("vp_only", data, traj, seed=0, epochs=1)
    path = tmp_path / "vp_only.pt"
    svm.save(fitted, path, meta={"data": "abc", "epochs": 1})
    assert svm.load(path).meta == {"data": "abc", "epochs": 1}
    with pytest.raises(Exception):
        svm.save(fitted, path, meta={"bad": lambda: None})   # not serialisable: the save fails...
    assert svm.load(path).meta == {"data": "abc", "epochs": 1}   # ...and the old checkpoint is untouched
    assert not list(tmp_path.glob("*.tmp*"))
