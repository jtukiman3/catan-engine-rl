import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def experiment():
    path = Path(__file__).resolve().parents[1] / "scripts/experiments/experiment_opening.py"
    spec = importlib.util.spec_from_file_location("opening_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_truncated_game_has_no_terminal_training_reward(experiment):
    row = experiment.one_game((1, 0, None, "uniform", "python", 1, False))
    assert row["outcome"] == "truncated"
    assert row["reward"] is None and not row["win"]
    assert row["decision"]["gradient"] is not None


def test_contexts_include_every_seat_and_hide_seed_from_policy(experiment):
    contexts, example = experiment.contexts_for_seeds([1, 2], "python")
    assert [(row["seed"], row["seat"]) for row in contexts] == [
        (seed, seat) for seed in (1, 2) for seat in range(3)]
    assert "seed" not in example and "seed" not in example["view"]
    assert len(contexts[0]["matrix"]) > len(contexts[1]["matrix"])


def test_paired_cluster_intervals_keep_all_three_seats_together(experiment):
    rows = []
    for seed in (1, 2, 3):
        for arm in ("uniform", "pips"):
            for seat in range(3):
                rows.append({"arm": arm, "seed": seed, "seat": seat, "outcome": "completed",
                             "win": arm == "pips" and seat == 0, "steps": 10,
                             "decision": {"production_pips": 10}, "replicate": seed - 1})
    summary = experiment.summarize_evaluation(rows)
    assert summary["arms"]["pips"]["cluster_ci95"] == pytest.approx([1 / 3, 1 / 3])
    delta = summary["comparisons"]["pips_minus_uniform"]
    assert delta["difference"] == pytest.approx(1 / 3)
    assert delta["paired_cluster_ci95"] == pytest.approx([1 / 3, 1 / 3])


def test_evaluation_errors_are_not_silently_excluded(experiment):
    with pytest.raises(RuntimeError, match="evaluation failure"):
        experiment.summarize_evaluation([{"arm": "uniform", "outcome": "error", "seed": 1}])


def test_scalar_control_preserves_probabilities_under_resource_rearrangement(experiment):
    from catan_engine.opening import FEATURE_NAMES, probabilities
    _, example = experiment.contexts_for_seeds([1], "python")
    contexts = experiment.synthetic_contexts(example, 8)
    weights = [4.0] * 5 + [0.0] * (len(FEATURE_NAMES) - 5)
    distributions = [probabilities(row["matrix"], weights) for row in contexts]
    for distribution in distributions[1:]:
        assert distribution == pytest.approx(distributions[0], abs=1e-12)


def test_experiment_rejects_seed_leakage_and_unbalanced_replicates(experiment):
    experiment.validate_seed_splits(180, 576, 240)
    experiment.validate_seed_splits(3, 48, 3)
    with pytest.raises(ValueError, match="overlap"):
        experiment.validate_seed_splits(50001, 0, 240)
    with pytest.raises(ValueError, match="overlap"):
        experiment.validate_seed_splits(180, 1601, 240)
    with pytest.raises(ValueError, match="multiple of three"):
        experiment.validate_seed_splits(180, 576, 241)
