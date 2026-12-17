import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "training"))

import tune_builder_cma as tune  # noqa: E402
from builder_cma import CMAES  # noqa: E402
from catan_engine import headless  # noqa: E402
from catan_engine.builder_params import DEFAULT_WEIGHTS  # noqa: E402


def test_cma_state_round_trip_reproduces_the_samples():
    es = CMAES(np.zeros(6), .5, 8, seed=3)
    state = es.state()
    first = es.ask([np.ones(6) * .2])
    again = CMAES.from_state(state).ask([np.ones(6) * .2])
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert np.allclose(first[0], .2)  # a short injected step is kept as given


def test_cma_clips_far_injections_and_climbs_a_quadratic():
    es = CMAES(np.zeros(4), .3, 8, seed=1)
    far = es.ask([np.full(4, 100.0)])[0]
    assert np.linalg.norm(far) < 10 * .3 * 2
    target = np.array([1.0, -1.0, .5, 2.0])
    es = CMAES(np.zeros(4), .5, 10, seed=2)
    for _ in range(40):
        points = es.ask()
        es.tell(points, [-np.sum((p - target) ** 2) for p in points])
    assert np.linalg.norm(es.mean - target) < .1


def test_zero_parameters_decode_to_the_default_builder():
    assert tune.decode("fixed", np.zeros(10)) == {"early": DEFAULT_WEIGHTS, "late": None}
    assert tune.decode("phased", np.zeros(20)) == {"early": DEFAULT_WEIGHTS, "late": DEFAULT_WEIGHTS}
    assert tune.weights_of(np.full(10, 9.0))["income"] == DEFAULT_WEIGHTS["income"] * np.exp(3)


def test_seed_sets_are_disjoint_and_generations_use_fresh_boards():
    tune.check_disjoint()
    a, b = tune.training_tasks(0), tune.training_tasks(1)
    assert {t["board_seed"] for t in a if "board_seed" in t}.isdisjoint({t["board_seed"] for t in b if "board_seed" in t})
    per_panel = {p: sum(t["panel"] == p for t in a) for p in tune.PROTOCOL["panels"]}
    assert per_panel == {"local3": 150, "local4": 160, "ext3": 102, "ext4": 100}


def test_local_worker_matches_headless_for_the_default_candidate():
    cand = {"index": 0, **tune.decode("fixed", np.zeros(10))}
    for task in [t for t in tune.training_tasks(0) if t["panel"] in ("local3", "local4") and t["board"] == 0]:
        row = tune.play_local((task, cand))
        n = task["players"]
        lineup = ["builder"] * n
        ref = headless.play_game(task["seed"], lineup, rotation=0, players=n, board_seed=task["board_seed"],
                                 stats=False)
        assert row["outcome"] == ref["outcome"] == "completed"
        assert row["winner"] == ref["winner"] and row["scores"] == ref["true_scores"] and row["turns"] == ref["turns"]
        assert row["won"] == (ref["winner"] == task["seat"])


def test_cached_games_are_keyed_by_exact_weights_not_candidate_index():
    task = tune.training_tasks(0)[0]
    a = {"index": 0, **tune.decode("fixed", np.zeros(10))}
    b = {"index": 0, **tune.decode("fixed", np.full(10, .1))}
    assert tune.job_id(task, a) != tune.job_id(task, b)
    assert tune.job_id(task, a) == tune.job_id(dict(task), dict(a))
    assert tune.job_id(task, a) != tune.job_id(task, a, verify=True)
    assert tune.job_id(task, a) != tune.job_id({**task, "seat": 1}, a)
