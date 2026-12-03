"""Setup x play factorial: decision routing, cell factories, crossed seating and the effect estimator."""
import math

import numpy as np
import pytest

from catan_engine import experiments, headless
from catan_engine import setup_play_factorial as spf
from catan_engine import setup_play_factorial_analysis as spa
from catan_engine.headless import make_env

MODULE = "catan_engine.setup_play_factorial"


class Recorder:
    """Stub policy: records the phases it is asked about and plays like the random policy."""

    def __init__(self, reports=False):
        self.phases, self.bound = [], []
        self.inner = headless.POLICIES["random"](0)
        if reports:
            self.game_report = lambda: {"calls": len(self.phases)}

    def choose_action(self, observation):
        self.phases.append(observation["view"]["phase"])
        return self.inner.choose_action(observation)

    def bind_env(self, env):
        self.bound.append(env)

    def cost(self):
        return {"calls": len(self.phases)}


def _play(agents, *, scenario="base", seed=7, board_seed=31, max_decisions=None, cities_knights=False, players=4):
    env = make_env(scenario, players, board_seed=board_seed, max_steps=5000, cities_knights=cities_knights)
    observation = env.reset(seed=seed)
    actions = []
    while env.actor is not None and (max_decisions is None or len(actions) < max_decisions):
        actor = env.actor
        action = agents[actor].choose_action(observation)
        actions.append((actor, action))
        observation = env.step(actor, action)["observation"]
    return actions, env


def test_setup_decisions_go_to_the_setup_policy_and_the_rest_to_the_play_policy():
    setups, plays = [Recorder() for _ in range(4)], [Recorder() for _ in range(4)]
    agents = [spf.SetupComposite(s, p) for s, p in zip(setups, plays)]
    actions, env = _play(agents, max_decisions=60)
    assert sum(len(s.phases) for s in setups) == 16  # 4 seats x (2 settlements + 2 routes)
    assert all(set(s.phases) == {"setup_settlement", "setup_route"} for s in setups)
    assert all(not set(p.phases) & set(spf.SETUP_PHASES) for p in plays)
    assert plays[actions[16][0]].phases[0] == "roll"  # the first roll is the first normal turn
    assert [a.decisions["setup"] for a in agents] == [4, 4, 4, 4]


def test_is_setup_decision_covers_pre_roll_choices_but_not_the_first_roll():
    view = {"phase": "choose_gold", "turn": 0, "last_roll": None, "roll_stats": {"total": 0}}
    assert spf.is_setup_decision({"view": view})
    assert not spf.is_setup_decision({"view": {**view, "phase": "roll"}})
    assert not spf.is_setup_decision({"view": {**view, "last_roll": [3, 4], "roll_stats": {"total": 1}}})
    assert not spf.is_setup_decision({"view": {**view, "turn": 2}})
    assert spf.is_setup_decision({"view": {**view, "phase": "setup_route", "turn": 5}})


def test_hooks_are_forwarded_to_both_policies():
    setup, play = Recorder(reports=True), Recorder(reports=True)
    composite = spf.SetupComposite(setup, play)
    composite.bind_env("env")
    assert setup.bound == ["env"] and play.bound == ["env"]
    assert composite.game_report() == {"setup": {"calls": 0}, "play": {"calls": 0}}
    assert composite.cost() == {"calls": 0}  # other attributes: the play policy's
    same = Recorder(reports=True)
    shared = spf.SetupComposite(same, same)
    shared.bind_env("env")
    assert same.bound == ["env"] and shared.game_report() == {"calls": 0}
    assert not hasattr(spf.SetupComposite(Recorder(), Recorder()), "game_report")


def test_one_object_as_both_plays_exactly_as_that_object():
    from catan_engine.builder_params import port_route_tuned
    alone, _ = _play([port_route_tuned(100 + s) for s in range(4)])
    wrapped = []
    for s in range(4):
        bot = port_route_tuned(100 + s)
        wrapped.append(spf.SetupComposite(bot, bot, mode="base"))
    composite, env = _play(wrapped)
    assert composite == alone and env.game.winner is not None


def test_generic_setup_is_exactly_the_setup_mcts_plays():
    from catan_engine.expansion_builder import ExpansionBuilder
    from catan_engine.expansion_mcts import SearchPolicy
    mcts, _ = _play([SearchPolicy(50 + s) for s in range(4)], max_decisions=16)
    generic, _ = _play([ExpansionBuilder(50 + s) for s in range(4)], max_decisions=16)
    assert mcts == generic


def test_setup_depends_only_on_the_setup_source():
    learned_tuned, _ = _play([spf.FACTORIES["base_learned__tuned"](9 + s) for s in range(4)], max_decisions=16)
    learned_mcts, _ = _play([spf.FACTORIES["base_learned__mcts"](9 + s) for s in range(4)], max_decisions=16)
    generic_tuned, _ = _play([spf.FACTORIES["base_generic__tuned"](9 + s) for s in range(4)], max_decisions=16)
    assert learned_tuned == learned_mcts
    assert learned_tuned != generic_tuned


def test_cells_are_resolvable_factories_with_a_mode_guard():
    assert len(spf.cells("base")) == 6 and len(spf.cells("ns")) == 6 and len(spf.cells("ck")) == 6
    for name in spf.cells("base") + spf.cells("ns") + spf.cells("ck"):
        factory = headless.resolve_policy(f"{MODULE}:{name}")
        assert factory.__name__ == name
        assert spf.parse_cell(f"{MODULE}:{name}")[0] == name.split("_")[0]
    with pytest.raises(ValueError):
        spf.parse_cell("base_tuned__random")
    agent = spf.FACTORIES["ns_generic__room"](1)
    env = make_env("base", 4, board_seed=3)
    with pytest.raises(ValueError, match="seafarers"):
        agent.choose_action(env.reset(seed=3))
    with pytest.raises(ValueError, match="'ck'"):
        spf.FACTORIES["ck_generic__room"](1).choose_action(env.reset(seed=3))


# ----- Cities & Knights cells -----

def _setup_moves(actions):
    return actions[:next(i for i, (_, a) in enumerate(actions) if a["type"] == "roll")]


def test_ck_cells_are_the_existing_bots():
    from catan_engine import builder_models as bm
    from catan_engine.expansion_mcts import SearchPolicy
    existing = {"generic__room": lambda s: bm.playable_builder("base", ["cities_knights"], s, learned_setup=False),
                "generic__full": lambda s: bm.ck_room_builder_full(s).policy,
                "learned__room": bm.ck_room_builder, "learned__full": bm.ck_room_builder_full,
                "generic__mcts": SearchPolicy, "learned__mcts": bm.ck_room_mcts}
    assert sorted(existing) == sorted(c.split("_", 1)[1] for c in spf.cells("ck"))
    for cell, make in existing.items():
        composite = spf.FACTORIES[f"ck_{cell}"](5)
        assert composite.setup_policy is composite.play_policy  # one instance: the bot itself
        assert type(composite.play_policy) is type(make(5))
        decisions = 30 if cell.endswith("mcts") else 160
        ours, _ = _play([spf.FACTORIES[f"ck_{cell}"](70 + s) for s in range(4)], cities_knights=True,
                        max_decisions=decisions)
        theirs, _ = _play([make(70 + s) for s in range(4)], cities_knights=True, max_decisions=decisions)
        assert ours == theirs, cell


def test_ck_setup_depends_only_on_the_setup_source():
    for players in (3, 4):
        runs = {cell: _setup_moves(_play([spf.FACTORIES[f"ck_{cell}"](20 + s) for s in range(players)],
                                         cities_knights=True, players=players, max_decisions=40)[0])
                for cell in ("generic__room", "generic__full", "generic__mcts", "learned__room", "learned__full",
                             "learned__mcts")}
        assert len(runs["generic__room"]) == 4 * players
        assert runs["generic__room"] == runs["generic__full"] == runs["generic__mcts"]
        assert runs["learned__room"] == runs["learned__full"] == runs["learned__mcts"]
        assert runs["generic__room"] != runs["learned__room"]


def test_ck_generic_setup_is_the_default_expansion_builder_setup():
    from catan_engine.expansion_builder import ExpansionBuilder
    generic, _ = _play([spf.FACTORIES["ck_generic__room"](40 + s) for s in range(4)], cities_knights=True,
                       max_decisions=16)
    default, _ = _play([ExpansionBuilder(40 + s) for s in range(4)], cities_knights=True, max_decisions=16)
    assert generic == default


def test_a_crossed_cell_plays_a_full_game():
    row = headless.play_game(11, [f"{MODULE}:{c}" for c in spf.cells("base")[:4]], board_seed=12, players=4,
                             stats=False, keep_replay=True)
    assert row["outcome"] == "completed" and row["error"] is None
    seats = spa.game_seats(row["replay"], {**row, "task_id": "t", "board_index": 0})
    assert [s["won"] for s in seats].count(1) == 1
    assert all(s["total_pips"] == sum(s["features"][f"pips_{r}"] for r in spa.RESOURCES) + s["features"]["pips_gold"]
               for s in seats)
    assert sum(s["longest_road"] for s in seats) <= 1 and all(s["new_island"] is None for s in seats)


# ----- crossed seating in the experiment framework -----

def _spec(**overrides):
    spec = {"name": "spf-test", "question": "q", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 4}, "boards": {"count": 2, "seed": 5},
            "lineup": ["random", "weighted", "builder", f"{MODULE}:base_tuned__tuned", f"{MODULE}:base_tuned__mcts",
                       f"{MODULE}:base_generic__tuned"], "seating": "cyclic_windows"}
    spec.update(overrides)
    return spec


def test_window_offsets_balance_three_seats_and_every_pair():
    from itertools import combinations
    spec = _spec(rules={"scenario": "base", "players": 3}, window_offsets=[0, 1, 3])
    assert experiments.validate(spec) == []
    resolved = {"lineup": spec["lineup"], "seating": "cyclic_windows", "window_offsets": [0, 1, 3],
                "rules": {"players": 3}, "boards": {"seed": 5, "count": 1, "mode": "random"}, "dice_per_board": 1}
    tasks = experiments.expand(resolved)
    assert len(tasks) == 6 and all(len(set(t["seats"])) == 3 for t in tasks)
    for seat in range(3):
        assert sorted(t["seats"][seat] for t in tasks) == sorted(spec["lineup"])
    meetings = {pair: sum(set(pair) <= set(t["seats"]) for t in tasks) for pair in combinations(spec["lineup"], 2)}
    assert min(meetings.values()) >= 1  # windows 0..2 would never seat pool[i] with pool[i + 3]
    plain = experiments.expand({**resolved, "window_offsets": None})
    assert [t["seats"] for t in plain] == [[spec["lineup"][(r + k) % 6] for k in range(3)] for r in range(6)]
    for bad in ([0, 1], [1, 2, 3], [0, 0, 1], [0, 1, 6], "0,1,3", None):
        assert any("window_offsets" in e for e in experiments.validate({**spec, "window_offsets": bad}))
    assert any("window_offsets" in e for e in experiments.validate({**_spec(seating="fixed"), "window_offsets": [0, 1, 2, 3]}))
    # No offsets: the resolved spec (and so the identity of existing specs) has no window_offsets key.
    assert "window_offsets" not in experiments.resolve(_spec(boards={"count": 1, "seed": 5}))


def test_cyclic_windows_seat_every_pool_policy_in_every_seat_once_per_board():
    spec = _spec()
    assert experiments.validate(spec) == []
    resolved = {"lineup": spec["lineup"], "seating": "cyclic_windows", "rules": {"players": 4},
                "boards": {"seed": 5, "count": 2, "mode": "random"}, "dice_per_board": 1}
    tasks = experiments.expand(resolved)
    assert len(tasks) == 12
    for board in (0, 1):
        board_tasks = [t for t in tasks if t["board_index"] == board]
        assert len({t["seed"] for t in board_tasks}) == 1
        for seat in range(4):
            assert sorted(t["seats"][seat] for t in board_tasks) == sorted(spec["lineup"])
    assert any("at least 4" in e for e in experiments.validate(_spec(lineup=["random", "weighted", "builder"])))
    assert any("distinct" in e for e in experiments.validate(_spec(lineup=["random"] * 5)))
    assert any("one per seat" in e for e in experiments.validate(_spec(seating="all_rotations")))


# ----- estimator on synthetic data with known effects -----

def _synthetic(theta, positions, boards, seed, mode="base", offsets=(0, 1, 2, 3), setup_by_position=None):
    """Seat rows from a known model: each board plays the cyclic windows of the cell pool, winner ~ softmax.
    ``setup_by_position[i, k]``: extra log-odds of setup level i at pick position k."""
    setups, plays = list(spf.DESIGNS[mode]["setup"]), list(spf.DESIGNS[mode]["play"])
    pool = [(s, p) for s in setups for p in plays]
    n = len(offsets)
    extra = np.zeros((len(setups), n)) if setup_by_position is None else setup_by_position
    rng = np.random.default_rng(seed)
    seats = []
    for b in range(boards):
        for r in range(len(pool)):
            cells = [pool[(r + o) % len(pool)] for o in offsets]
            order = rng.permutation(n)  # setup position per seat
            u = np.array([theta[setups.index(s), plays.index(p)] + positions[order[k]]
                          + extra[setups.index(s), order[k]] for k, (s, p) in enumerate(cells)])
            prob = np.exp(u - u.max())
            winner = rng.choice(n, p=prob / prob.sum())
            for k, (s, p) in enumerate(cells):
                feats = {f: float(rng.normal()) for f in spa.R2_FEATURES}
                seats.append({"game": f"b{b}-r{r}", "board": f"b{b}", "seat": k, "setup_position": int(order[k]),
                              "policy": f"{MODULE}:{spf.cell_name(mode, s, p)}", "outcome": "completed",
                              "won": int(k == winner), "final_vp": 10 if k == winner else 6, "vp_round19": 7.0,
                              "turns": 70, "total_pips": 20, "ore_grain_pips": 8, "longest_road": 0,
                              "largest_army": 0, "new_island": None, "first_new_island_turn": None,
                              "features": feats})
    return seats


def test_the_estimator_recovers_main_effects_and_the_interaction():
    # Base: S = generic, tuned, learned; P = tuned, mcts. Learned setup helps under tuned play only.
    theta = np.array([[-0.2, 0.1], [0.0, 0.3], [0.4, 0.3]])
    positions = np.array([0.0, 0.1, -0.1, 0.05])
    seats = _synthetic(theta, positions, boards=700, seed=1)
    result = spa.analyze_seats(seats, draws=40, seed=3)
    est, ci = result["estimates"], result["bootstrap"]["ci95"]
    G, T, L = 0, 1, 2  # setup rows
    truth = {"S:learned-tuned:logodds": np.mean(theta[L] - theta[T]),
             "S:tuned-generic:logodds": np.mean(theta[T] - theta[G]),
             "P:mcts-tuned:logodds": np.mean(theta[:, 1] - theta[:, 0]),
             "SxP:(learned-generic)x(mcts-tuned):logodds": (theta[L, 1] - theta[G, 1]) - (theta[L, 0] - theta[G, 0]),
             "SxP:(learned-tuned)x(mcts-tuned):logodds": (theta[L, 1] - theta[T, 1]) - (theta[L, 0] - theta[T, 0])}
    # Tolerances ~3.5 sampling SDs (checked over 8 seeds: unbiased, SD 0.05 main / 0.11 interaction).
    tolerance = {"S": 0.2, "P": 0.2, "SxP": 0.4}
    for name, value in truth.items():
        assert abs(est[name] - value) < tolerance[name.split(":")[0]], (name, est[name], value)
        slack = tolerance[name.split(":")[0]] / 2.5  # 40 draws: rough interval ends
        assert ci[name][0] - slack < value < ci[name][1] + slack, (name, ci[name], value)
    # The interaction is clearly non-zero and has the right sign.
    assert ci["SxP:(learned-generic)x(mcts-tuned):logodds"][1] < 0
    assert result["fit"]["estimable"] and result["bootstrap"]["failed_draws"] == 0
    assert abs(est["pos_1"] - 0.1) < 0.12
    # Win-share effects have the log-odds' sign and a sensible size at p ~ 1/4.
    assert 1 < est["S:learned-tuned:pp"] < 12
    shares = sum(est[k] for k in est if k.startswith("variance:") and k.endswith("_share"))
    assert math.isclose(shares, 1.0)
    # Pure noise features: setup R^2 near zero (held out, so at most tiny, possibly negative).
    assert all(abs(r["mcfadden_r2"]) < 0.02 for r in result["setup_r2"]["by_play"].values())


def test_three_player_estimates_and_the_pick_position_table():
    # C&K design, 3 players, offsets 0, 1, 3. Learned setup helps by +0.4 only from the last pick position.
    theta = np.array([[0.0, 0.2, 0.1], [0.2, 0.4, 0.3]])
    positions = np.array([0.0, -0.05, -0.3])
    extra = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.4]])
    seats = _synthetic(theta, positions, boards=900, seed=4, mode="ck", offsets=(0, 1, 3), setup_by_position=extra)
    result = spa.analyze_seats(seats, draws=30, seed=2)
    assert result["players"] == 3 and math.isclose(result["fair_share"], 1 / 3)
    assert result["setups"] == ["generic", "learned"] and result["plays"] == ["room", "full", "mcts"]
    assert result["positions"] == 3 and abs(result["estimates"]["pos_2"] - (-0.3 + 0.2)) < 0.15
    pp = result["pick_positions"]
    est = pp["estimates"]
    # Rates of one position average to about the fair share over the cells; the gain is largest at the last pick.
    assert abs(np.mean([est[f"pos{k}:rate"] for k in range(3)]) - 1 / 3) < 0.01
    gains = [est[f"pos{k}:S:learned-generic:pp"] for k in range(3)]
    assert gains[2] > gains[0] + 3 and gains[2] > gains[1] + 3
    model = pp["setup_by_position_model"]
    assert model["df"] == 2 and model["p_value"] < 0.01
    assert abs(model["terms"]["S=learned:pos2"]["logodds"] - 0.4) < 0.2
    assert "pos2:S:learned-generic|P=mcts:pp" in pp["ci95"]
    text = spa.report_md(result, {"runs": [{"name": "synthetic"}], "skipped": {"error": 0, "no_replay": 0}})
    assert "## Pick position x setup x play" in text and "fair share 0.333" in text


def test_runs_of_different_player_counts_are_refused():
    three = _synthetic(np.zeros((2, 3)), np.zeros(3), boards=3, seed=1, mode="ck", offsets=(0, 1, 3))
    four = _synthetic(np.zeros((2, 3)), np.zeros(4), boards=3, seed=1, mode="ck")
    for s in four:
        s["game"], s["board"] = "4p-" + s["game"], "4p-" + s["board"]
    with pytest.raises(ValueError, match="player counts"):
        spa.analyze_seats(three + four, draws=0)


def test_chi2_tail():
    for x, df in ((3.841459, 1), (5.991465, 2), (9.487729, 4), (16.918978, 9)):
        assert abs(spa._chi2_sf(x, df) - 0.05) < 1e-5
    assert spa._chi2_sf(0.0, 3) == 1.0 and spa._chi2_sf(200.0, 2) < 1e-40


def test_variance_shares_of_a_pure_main_effect_matrix():
    only_s = spa.variance_shares(np.array([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]]))
    assert math.isclose(only_s["S_share"], 1.0) and math.isclose(only_s["SxP_share"], 0.0, abs_tol=1e-12)
    only_sp = spa.variance_shares(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert math.isclose(only_sp["SxP_share"], 1.0)


def test_report_writes_every_section():
    seats = _synthetic(np.zeros((2, 3)), np.zeros(4), boards=30, seed=2, mode="ns")
    result = spa.analyze_seats(seats, draws=5, seed=1)
    text = spa.report_md(result, {"runs": [{"name": "synthetic"}], "skipped": {"error": 0, "no_replay": 0}})
    for heading in ("## Main effects", "## Interaction", "## Variance of cell strengths", "## Cells",
                    "## How much does setup decide", "## Seat position"):
        assert heading in text
    assert result["setups"] == ["generic", "learned"] and result["plays"] == ["room", "lookahead", "mcts"]


def test_setup_features_include_placements_after_a_mid_setup_gold_pick():
    # Fog Islands, game seed 2: a setup ship reveals gold after three setup picks (found by the Codex review).
    row = headless.play_game(2, ["weighted"] * 4, scenario="fog-islands", players=4, max_steps=300, stats=False,
                             keep_replay=True)
    types = [d["action"]["type"] for d in row["replay"]["decisions"]]
    first_gold = types.index("choose_gold")
    assert types[:first_gold].count("setup_route") < 8  # the gold pick interrupts setup
    seats = spa.game_seats(row["replay"], {**row, "task_id": "t", "board_index": 0})
    assert all(s["total_pips"] > 0 for s in seats)
    view = {"phase": "choose_gold", "turn": 0, "last_roll": None, "roll_stats": {"total": 0}}
    assert spf.is_setup_decision({"view": view})


def test_the_same_run_twice_is_refused(tmp_path):
    import gzip, json
    run = tmp_path / "run"
    (run / "replays").mkdir(parents=True)
    (run / "spec.json").write_text(json.dumps({"name": "r", "identity": "x" * 64, "seating": "cyclic_windows",
                                               "lineup": [], "rules": {}}))
    with gzip.open(run / "games.jsonl.gz", "wt") as handle:
        handle.write(json.dumps({"task_id": "b0-d0-r0", "outcome": "completed", "replay_file": "replays/x.json.gz"})
                     + "\n")
    with pytest.raises(ValueError, match="once"):
        spa.extract([run, run])
