"""Initial placement rung 2: learned setup wrapper, weights export and head-to-head summary."""
import csv
import json
from pathlib import Path

import pytest

from catan_engine import initial_placement as ip
from catan_engine import initial_placement_learned as learned
from catan_engine.headless import make_env

NETWORK = {"sea_access", "island_distance", "island_reachable", "setup_ships"}
SPECS = Path(__file__).resolve().parents[1] / "experiments" / "specs"


class Recorder:
    """Stub post-setup policy: records the phases it was asked about, answers with the first template."""

    def __init__(self):
        self.calls = []

    def choose_action(self, observation):
        self.calls.append(observation["view"]["phase"])
        return dict(observation["action_templates"][0])

    def cost(self):
        return {"calls": len(self.calls)}


def _weights(mode, **weights):
    return {"format": learned.WEIGHTS_FORMAT, "version": learned.WEIGHTS_VERSION, "name": "test", "mode": mode,
            "weights": weights, "support": {k: {"p99": 10.0, "max": 12.0} for k in learned.SUPPORT_FEATURES}}


def test_settlements_are_scored_routes_and_play_are_delegated():
    env = make_env("base", 4, board_seed=11, max_steps=400)
    observation = env.reset(seed=11)
    stubs = [Recorder() for _ in range(4)]
    agents = [learned.LearnedSetup(stub, seat, "base-builder", mode="base") for seat, stub in enumerate(stubs)]
    while observation["view"]["phase"] in ip.SETUP_TYPES:
        observation = env.step(env.actor, agents[env.actor].choose_action(observation))["observation"]
    for stub, agent in zip(stubs, agents):
        assert stub.calls == ["setup_route", "setup_route"]  # settlements never reach the wrapped policy
        assert [entry["type"] for entry in agent.log] == ["setup_settlement"] * 2
    seat = env.actor
    action = agents[seat].choose_action(observation)
    assert stubs[seat].calls[-1] == observation["view"]["phase"] and action == observation["action_templates"][0]
    assert agents[seat].cost() == {"calls": 3}


def test_choice_is_the_argmax_of_the_fitted_score():
    env = make_env("base", 4, cities_knights=True, board_seed=12)
    observation = env.reset(seed=12)
    agent = learned.LearnedSetup(Recorder(), 3, "ck-builder", mode="ck")
    for _ in range(2):  # a settlement, then (after everyone's first round) the city
        while observation["view"]["phase"] != "setup_settlement" or env.actor != 0:
            observation = env.step(env.actor, observation["action_templates"][0])["observation"]
        action = agent.choose_action(observation)
        scores = {a["vertex"]: learned.score(agent.weights, learned.opening_features(observation["view"], a["vertex"]))
                  for a in observation["action_templates"]}
        assert scores[action["vertex"]] == max(scores.values())
        assert agent.log[-1]["score"] == max(scores.values())
        observation = env.step(0, action)["observation"]
    assert agent.log[-1]["features"]["second_is_city"] == 1
    assert sum(agent.log[-1]["features"][f"city_pips_{t}"] for t in ip.CITY_TERRAINS) > 0


def test_ties_break_by_the_wrapper_seed_only():
    env = make_env("base", 4, board_seed=13)
    observation = env.reset(seed=13)
    flat = _weights("base", port_3to1=1.0)  # most vertices tie at 0
    picks = {learned.LearnedSetup(Recorder(), seed, flat).choose_action(observation)["vertex"] for seed in range(8)}
    again = {learned.LearnedSetup(Recorder(), seed, flat).choose_action(observation)["vertex"] for seed in range(8)}
    assert picks == again and len(picks) > 1
    agent = learned.LearnedSetup(Recorder(), 0, flat)
    agent.choose_action(observation)
    assert agent.log[0]["ties"] > 1 and agent.log[0]["features"]["port_3to1"] == 1


@pytest.mark.parametrize("scenario,ck,weights,mode", [
    ("base", True, "ck-builder", "ck"),
    ("new-shores", False, "seafarers-builder", "seafarers"),
    ("new-shores", True, "combined-builder", "combined"),
    ("four-islands", False, "seafarers-builder", "seafarers"),
])
def test_live_features_equal_the_training_extraction(scenario, ck, weights, mode):
    """Serve-time features are the training-row code on the same state.

    (1) After each learned placement, the features logged for the chosen
    vertex equal ``setup_features`` on the engine's real view with the same
    pieces. (2) After the seat's second placement, every feature except the
    route-network ones equals the row ``extract`` writes from the replay
    (the network ones are taken at the end of setup in training, after the
    seat's second route and later seats' pieces; at decision time they are not
    on the board yet).
    """
    env = make_env(scenario, 4, cities_knights=ck, board_seed=5, max_steps=300)
    observation = env.reset(seed=5)
    agents = [learned.LearnedSetup(Recorder(), seat, weights, mode=mode) if seat % 2 == 0 else Recorder()
              for seat in range(4)]
    placements, routes = [[] for _ in range(4)], [[] for _ in range(4)]
    while observation["view"]["phase"] in ip.SETUP_TYPES:  # replay rows need only the setup decisions
        seat = env.actor
        action = agents[seat].choose_action(observation)
        observation = env.step(seat, action)["observation"]
        if action["type"] == "setup_settlement":
            placements[seat].append(action["vertex"])
            if seat % 2 == 0:
                real = ip.setup_features(env.observe(seat)["view"], seat, placements[seat], routes[seat])
                assert agents[seat].log[-1]["features"] == real
        elif action["type"] == "setup_route":
            routes[seat].append((action["edge"], action["kind"]))
    game = env.game
    row = {"outcome": "truncated", "winner": game.winner, "turns": game.turn, "seats": ["p"] * 4,
           "true_scores": [game._score(i, reveal_vp=True) for i in range(4)], "task_id": "t"}
    rows = ip.game_rows(env.replay_record(), row)
    for seat in (0, 2):
        live = agents[seat].log[-1]["features"]
        assert {k: v for k, v in live.items() if k not in NETWORK} == \
               {k: rows[seat][k] for k in live if k not in NETWORK}


def test_factories_refuse_another_mode_and_seafarers_weights_play_four_islands():
    observation = make_env("base", 4, board_seed=1).reset(seed=1)
    for factory in (learned.learned_ck_builder, learned.room_ck_builder, learned.learned_seafarers_builder):
        with pytest.raises(ValueError, match="games is playing a 'base' game"):
            factory(1).choose_action(observation)
    four = make_env("four-islands", 4, board_seed=2).reset(seed=2)
    assert learned.learned_seafarers_builder(2).choose_action(four)["type"] == "setup_settlement"
    with pytest.raises(ValueError, match="weights are for 'base' games"):
        learned.LearnedSetup(Recorder(), 0, "base-builder", mode="ck")


def test_weights_files_refuse_position_terms_and_other_formats(tmp_path):
    bad = _weights("base", pos_1=0.1)
    (tmp_path / "pos.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="unknown or excluded"):
        learned.load_weights(tmp_path / "pos.json")
    (tmp_path / "old.json").write_text(json.dumps({**_weights("base"), "version": 0}))
    with pytest.raises(ValueError, match="not a"):
        learned.load_weights(tmp_path / "old.json")
    for path in sorted(learned.WEIGHTS_DIR.glob("*.json")):  # shipped files load and carry their support
        data = learned.load_weights(path, json.loads(path.read_text())["mode"])
        assert set(data["support"]) >= set(learned.SUPPORT_FEATURES) and data["weights"]


def test_export_round_trip(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from catan_engine import initial_placement_fit as fit
    rows = tmp_path / "ip-base-builder-rows.csv"
    pd.DataFrame({**{f"pips_{r}": list(range(100)) for r in ip.RESOURCES}, "total_pips": [5] * 100}).to_csv(rows)
    fit_dir = tmp_path / "fit"
    fit_dir.mkdir()
    terms = {"pips_ore": 0.3, "distinct_resources": 0.8, "port_3to1": 0.5, "pos_1": 0.1, "pos_3": 0.2}
    pd.DataFrame([{"condition": "base-builder", "mode": "base", "policy": "builder", "model": model, "kind": "coef",
                   "term": term, "coef": value} for model in ("win", "pace") for term, value in terms.items()]
                 ).to_csv(fit_dir / "coefficients.csv", index=False)
    (fit_dir / "summary.json").write_text(json.dumps({"inputs": [str(rows)], "conditions": [
        {"name": "base-builder", "mode": "base", "policy": "builder", "games": 25, "features": list(terms),
         "dropped_features": {"pos_2": "test"}}]}))
    [path] = fit.export_weights(fit_dir, tmp_path / "out")
    data = learned.load_weights(path, "base")
    assert data["weights"] == {"pips_ore": 0.3, "distinct_resources": 0.8, "port_3to1": 0.5}
    assert data["excluded"] == {"pos_1": 0.1, "pos_3": 0.2}
    assert data["support"]["pips_ore"]["p99"] == pytest.approx(98.01) and data["support"]["total_pips"]["max"] == 5
    agent = learned.LearnedSetup(Recorder(), 0, path, mode="base")
    observation = make_env("base", 4, board_seed=3).reset(seed=3)
    assert agent.choose_action(observation)["type"] == "setup_settlement"
    with pytest.raises(ValueError, match="no fitted condition"):
        fit.export_weights(fit_dir, tmp_path / "out", ["ck-builder"])


def _rows(path, games):
    fields = ["task_id", "board_index", "policy", "won", "vp_round19", "cities_pillaged", "first_new_island_turn",
              *learned.SUPPORT_FEATURES]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for g, (winner, island) in enumerate(games):
            for seat in range(4):
                arm = "x:learned_base_builder" if seat in (0, 1) else "x:room_base_builder"
                writer.writerow({"task_id": f"b{g // 2}-r{g % 2}", "board_index": g // 2, "policy": arm,
                                 "won": int(seat == winner), "vp_round19": 8 if seat < 2 else 6,
                                 "cities_pillaged": int(seat == 3), "first_new_island_turn": island if seat == 0 else "",
                                 **{k: 11 if seat == 0 else 5 for k in learned.SUPPORT_FEATURES}})


def test_summary_differences_and_support(tmp_path):
    pytest.importorskip("numpy")
    _rows(tmp_path / "rows.csv", [(0, 40), (1, 40), (2, 40), (0, 40)])
    result = learned.summarize(tmp_path / "rows.csv", _weights("base"), draws=200)
    assert result["games"] == 4 and result["boards"] == 2
    assert result["win_rate_diff"]["estimate"] == pytest.approx((3 / 2 - 1 / 2) / 4)
    assert result["vp_round19_diff"]["estimate"] == pytest.approx(2.0)
    assert result["vp_round19_diff"]["ci95"] == [pytest.approx(2.0), pytest.approx(2.0)]
    assert result["cities_pillaged_diff"]["estimate"] == pytest.approx(-0.5)
    assert result["new_island_reached_diff"]["estimate"] == pytest.approx(0.5)
    assert result["out_of_support_rate"]["learned"]["pips_ore"] == 0.5
    assert result["out_of_support_rate"]["learned"]["any_resource"] == 0.5
    assert result["out_of_support_rate"]["current"]["any_resource"] == 0
    assert "| win rate |" in learned.format_summary(result, "t")


def test_training_seeds_are_disjoint_from_every_other_initial_placement_spec():
    """Data-generation specs (one policy, ``seating: fixed``) share no board or dice seed with any other
    ip-* spec. Head-to-heads may share seeds with each other on purpose (fixed- vs random-board weights
    play the same boards)."""
    from catan_engine import experiments
    seeds, data = {}, set()
    for path in sorted(SPECS.glob("ip-*.json")):
        spec = json.loads(path.read_text())
        resolved = {"lineup": spec["lineup"], "seating": spec["seating"], "dice_per_board": spec["dice_per_board"],
                    "boards": dict(spec["boards"])}
        seeds[path.name] = {s for task in experiments.expand(resolved) for s in (task["seed"], task["board_seed"]) if s}
        if spec["seating"] == "fixed":
            data.add(path.name)
    assert len(data) == 8 and len(seeds) == 15
    for name in data:
        for other, values in seeds.items():
            assert other == name or not seeds[name] & values, f"{name} shares seeds with {other}"


def test_random_board_conditions_keep_their_policy_kind(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from catan_engine import initial_placement_fit as fit
    rows = [{"task_id": f"g{g}", "mode": "seafarers", "players": 4, "seat": s, "setup_position": s,
             "won": int(s == g % 4), "outcome": "completed", "vp_round19": 5, "total_pips": 10 + s + g,
             "pips_ore": s + g, "rounds": 20} for g in range(8) for s in range(4)]
    for name in ("ip-seafarers-builder-rows.csv", "ip-seafarers-builder-random-rows.csv"):
        pd.DataFrame(rows).to_csv(tmp_path / name, index=False)
    fixed = fit.load_condition(tmp_path / "ip-seafarers-builder-rows.csv")
    rand = fit.load_condition(tmp_path / "ip-seafarers-builder-random-rows.csv")
    assert (rand.name, rand.kind) == ("seafarers-builder-random", "builder") and fixed.kind == "builder"
    with pytest.raises(ValueError, match="share a mode and post-setup policy"):
        fit.run([tmp_path / "ip-seafarers-builder-rows.csv", tmp_path / "ip-seafarers-builder-random-rows.csv"],
                tmp_path / "out", n_boot=2, folds=2)
