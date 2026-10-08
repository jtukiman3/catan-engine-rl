"""sequence_rows.walk_replay: deterministic, label-consistent, leak-free rows from a replay."""
import copy

import numpy as np
import pytest

from catan_engine import sequence_rows as sr
from catan_engine.builder_features import FEATURE_VERSION
from catan_engine.headless import play_game


@pytest.fixture(scope="module")
def game():
    """One finished weighted/weighted/random game on a random board, with its replay."""
    row = play_game(11, ["weighted", "weighted", "random"], domestic_trade=False, target_score=10,
                    keep_replay=True, stats=False, board_seed=20261008)
    assert row["outcome"] == "completed", row
    return row


def test_feature_version_and_names_are_the_builder_snapshot():
    assert FEATURE_VERSION == 2
    assert len(sr.SNAPSHOT_FEATURES) == 56
    assert sr.SNAPSHOT_FEATURES[:4] == ("vp", "vp_needed", "leader_vp", "vp_margin")


def test_walk_is_deterministic_and_shapes_agree(game):
    first = sr.walk_replay(game["replay"], expected_fingerprint=game["replay"]["fingerprint"])
    second = sr.walk_replay(game["replay"], expected_fingerprint=game["replay"]["fingerprint"])
    assert first.names == list(sr.SNAPSHOT_FEATURES)
    n = len(first.features)
    assert n > 0 and first.features.shape == (n, 56) and first.features.dtype == np.float32
    assert first.keys.shape == (n, 4) and first.hands.shape == (n, 3, 5)
    assert first.development.shape == (n, 3, 5) and first.true_vp.shape == (n, 3)
    assert first.production.shape == (n, 5) and first.losses.shape == (n,)
    for name in ("features", "keys", "hands", "development", "true_vp", "production", "losses"):
        assert np.array_equal(getattr(first, name), getattr(second, name)), name
    # every turn start has exactly one row per seat, in seat order
    turns = first.keys[:, 0]
    assert all(list(first.keys[turns == t, 1]) == [0, 1, 2] for t in np.unique(turns))
    assert np.all(np.diff(turns) >= 0)


def test_labels_agree_with_the_played_game(game):
    rows = sr.walk_replay(game["replay"])
    assert rows.winner == game["winner"]
    assert rows.final_vp == game["true_scores"]
    assert rows.turns == game["turns"] and rows.outcome == "completed"
    assert rows.fingerprint == game["replay"]["fingerprint"]
    # the own-VP feature is the seat's true VP (Builder's vp feature includes own hidden VP cards)
    own = rows.true_vp[np.arange(len(rows.keys)), rows.keys[:, 1]]
    assert np.array_equal(rows.features[:, rows.names.index("vp")].astype(int), own)
    # hands are the real hands: the hand_size feature matches the omniscient count of the same seat
    sizes = rows.hands[np.arange(len(rows.keys)), rows.keys[:, 1]].sum(axis=1)
    assert np.array_equal(rows.features[:, rows.names.index("hand_size")].astype(int), sizes)


def test_rows_never_depend_on_the_future(game):
    full = sr.walk_replay(game["replay"])
    cut_turn = int(full.keys[len(full.keys) // 2, 0])
    cut = copy.deepcopy(game["replay"])
    # keep decisions up to and including the last one taken on turn cut_turn, by replaying and counting steps
    keep = int(full.keys[full.keys[:, 0] == cut_turn + 1, 2].min()) if (full.keys[:, 0] > cut_turn).any() else None
    assert keep is not None
    cut["decisions"] = cut["decisions"][:keep]
    cut["fingerprint"] = None
    partial = sr.walk_replay(cut)
    # after ``keep`` decisions the game sits at the start of turn cut_turn + 1, so that turn's rows exist too
    mask = full.keys[:, 0] <= cut_turn + 1
    assert np.array_equal(partial.features, full.features[mask])
    assert np.array_equal(partial.production, full.production[mask])
    assert np.array_equal(partial.losses, full.losses[mask])
    assert partial.outcome == "truncated" and partial.winner is None


def test_production_and_losses_match_the_event_facts(game):
    rows = sr.walk_replay(game["replay"])
    # production is non-negative, losses non-negative, and the first row of every seat has zero of both
    assert rows.production.min() >= 0 and rows.losses.min() >= 0
    for seat in range(3):
        first = np.flatnonzero(rows.keys[:, 1] == seat)[0]
        assert rows.production[first].sum() == 0 and rows.losses[first] == 0
    assert rows.production.sum() > 0


def test_fingerprint_mismatch_is_rejected(game):
    with pytest.raises(sr.ReplayMismatch):
        sr.walk_replay(game["replay"], expected_fingerprint="0" * 64)


def test_a_game_that_ends_in_setup_yields_no_rows(game):
    replay = copy.deepcopy(game["replay"])
    replay["decisions"] = replay["decisions"][:4]
    replay["fingerprint"] = None
    rows = sr.walk_replay(replay)
    assert len(rows.features) == 0 and rows.features.shape == (0, 56)
    assert rows.outcome == "truncated"
