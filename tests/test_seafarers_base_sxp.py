"""Seafarers setup v2 (SeaSnakeSetup, seafarers-builder-v2) and the F1-F3 setup x play cells."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

import numpy as np
import pytest

from catan_engine import initial_placement_learned as learned
from catan_engine import initial_placement_seafarers_v2 as sea
from catan_engine import initial_placement_snake as snake
from catan_engine import seafarers_base_sxp as sxp
from catan_engine.headless import make_env
from catan_engine.setup_play_factorial import SetupComposite, is_setup_decision, parse_cell

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "experiments" / "specs"
BASE_COMMIT = "079d5c0"
NEW_SPECS = ("seafarers-base-sxp-f1-ns4p-2026-12-05", "seafarers-base-sxp-f2-ns4p-2026-12-05",
             "seafarers-base-sxp-f3-base4p-2026-12-05")
CITYLESS = [f for f in sea.SEA_V2_FEATURES if not f.startswith("city_pips")]


def _setup_game(scenario, board_seed, policies, players=4, seed=None):
    """Play the setup phase with ``policies`` (one per seat); return [(seat, action)] and the env."""
    env = make_env(scenario, players, board_seed=board_seed, max_steps=500)
    env.reset(seed=board_seed if seed is None else seed)
    actions = []
    while env.game.setup_index < len(env.game.setup_order):
        seat = env.actor
        obs = env.observe(seat)
        action = policies[seat].choose_action(obs)
        actions.append((seat, action))
        env.step(seat, action)
    return actions, env


def _first_pick_states(board_seed, players=4):
    """(seat position b, observation) at every seat's first settlement, others placed by the room Builder."""
    room = [sxp._ns_room(100 + s) for s in range(players)]
    env = make_env("new-shores", players, board_seed=board_seed, max_steps=500)
    env.reset(seed=board_seed)
    out = []
    while env.game.setup_index < len(env.game.setup_order):
        seat = env.actor
        obs = env.observe(seat)
        view = obs["view"]
        if view["phase"] == "setup_settlement" and not any(b["owner"] == seat for b in view["buildings"].values()):
            out.append((len(view["buildings"]), obs))
        env.step(seat, room[seat].choose_action(obs))
    return out


# ---------------------------------------------------------------- weights and scorer

def test_seafarers_v2_weights_load_and_are_selected_blocks():
    data = sea.load_sea_weights("seafarers-builder-v2")
    assert data["version"] == 2 and data["mode"] == "seafarers"
    assert set(data["weights"]) <= set(sea.SEA_V2_FEATURES)
    extra = set(data["weights"]) - set(learned.SCORED_FEATURES)
    chosen = {c for g in data["selection"]["groups"] for c in sea.SEA_V2_GROUPS[g]}
    assert extra == chosen and chosen
    assert data["selection"]["oof_vs_v1_ci95"][0] > 0
    with pytest.raises(ValueError):
        sea.load_sea_weights("seafarers-builder-v2", mode="base")
    with pytest.raises(ValueError):
        sea.load_sea_weights({**data, "weights": {"not_a_feature": 1.0}})
    v1 = sea.load_sea_weights("seafarers-builder-random")
    assert v1["version"] == 1


@pytest.mark.parametrize("board", [11, 12, 13])
def test_sea_pair_scorer_matches_reference_features(board):
    rng = random.Random(board)
    states = _first_pick_states(board)
    weights = [sea.load_sea_weights("seafarers-builder-v2")["weights"],
               {f: rng.uniform(-1, 1) for f in CITYLESS}]
    worst = 0.0
    for _, obs in states[::2]:
        view = obs["view"]
        seat = view["you"]["id"]
        verts = sorted(a["vertex"] for a in obs["action_templates"])
        for w in weights:
            scorer = sea.SeaPairScorer(view, w, verts)
            for i in range(len(verts)):
                worst = max(worst, abs(sea.score(w, sea.sea_opening_features(view, verts[i])) - scorer.single[i]))
            for _ in range(25):
                i, j = rng.sample(range(len(verts)), 2)
                if scorer.block[i, j]:
                    continue
                hv = learned.hypothetical_view(learned.hypothetical_view(view, verts[i]), verts[j])
                f = sea.sea_extended_features(hv, seat, [verts[i], verts[j]], [])
                worst = max(worst, abs(sea.score(w, f) - scorer.pair[i, j]))
    assert worst < 1e-9


# ---------------------------------------------------------------- decisions

def test_v1_myopic_rule_equals_learned_setup():
    """SeaSnakeSetup(v1 weights, lookahead=False) makes the room LearnedSetup's decisions."""
    for board in (21, 22):
        a, _ = _setup_game("new-shores", board, [sxp._ns_room_learned(50 + s) for s in range(4)])
        b, _ = _setup_game("new-shores", board, [sea.SeaSnakeSetup(sxp._ns_room(50 + s), 50 + s,
                                                                   "seafarers-builder-random", lookahead=False)
                                                 for s in range(4)])
        assert a == b


@pytest.mark.parametrize("factory", ["sxpns_v2_snake__room", "sxpns_v1_snake__room", "sxpbase_v1_snake__tuned"])
def test_cells_are_deterministic(factory):
    make = getattr(sxp, factory)
    scenario = "base" if factory.startswith("sxpbase") else "new-shores"
    a, _ = _setup_game(scenario, 31, [make(7 + s) for s in range(4)])
    b, _ = _setup_game(scenario, 31, [make(7 + s) for s in range(4)])
    assert a == b


def test_sea_snake_speed_and_kinds():
    kinds, seconds = {}, []
    for board in (41, 42, 43):
        bots = [sxp.ns_v2_snake(60 + s) for s in range(4)]
        _setup_game("new-shores", board, bots)
        for bot in bots:
            for r in bot.log:
                kinds.setdefault(r["kind"], []).append(r["seconds"])
    assert set(kinds) == {"snake", "pair", "second"}
    lookahead = kinds["snake"] + kinds["pair"]
    assert statistics.median(lookahead) < 0.010
    assert max(lookahead) < 0.100


def test_turnaround_seat_takes_best_pair():
    """Seat 3 (last pick) evaluates (settlement, second settlement) jointly: its value is the best legal pair."""
    weights = sea.load_sea_weights("seafarers-builder-v2")["weights"]
    checked = 0
    for board in (51, 52, 53, 54):
        for b, obs in _first_pick_states(board):
            if b != 3:
                continue
            view = obs["view"]
            bot = sxp.ns_v2_snake(5)
            _, record = bot.decide(view, obs["action_templates"])
            assert record["kind"] == "pair"
            verts = sorted(a["vertex"] for a in obs["action_templates"])
            scorer = sea.SeaPairScorer(view, weights, verts)
            best = max(scorer.pair[i, j] for i in range(len(verts)) for j in range(len(verts))
                       if not scorer.block[i, j])
            assert record["score"] == pytest.approx(best, abs=1e-9)
            myopic = int(np.argmax(scorer.single))
            partner = max(scorer.pair[myopic, j] for j in range(len(verts)) if not scorer.block[myopic, j])
            assert record["score"] >= partner - 1e-9
            checked += 1
    assert checked == 4


def test_snake_values_use_opponent_lookahead():
    """Seats 0-2 simulate later picks: the value of a first settlement is never above its unconstrained best pair."""
    weights = sea.load_sea_weights("seafarers-builder-v2")["weights"]
    for b, obs in _first_pick_states(61):
        if b == 3:
            continue
        view = obs["view"]
        verts = sorted(a["vertex"] for a in obs["action_templates"])
        scorer = sea.SeaPairScorer(view, weights, verts)
        legal = np.ones(len(verts), bool)
        values = snake.snake_values(scorer, legal, 4, b)
        upper = np.where(~scorer.block, scorer.pair, -np.inf).max(axis=1)
        assert np.all(values <= upper + 1e-9)
        if b == 0:
            assert np.any(values < upper - 1e-9)  # three opponents pick before our second settlement


def test_base_snake_turnaround_pair():
    from catan_engine.initial_placement_snake import PairScorer
    weights = snake.load_weights_v2("base-builder", "base")["weights"]
    room = [sxp._port_route_tuned(5 + s) for s in range(4)]
    env = make_env("base", 4, board_seed=71, max_steps=500)
    env.reset(seed=71)
    found = 0
    while env.game.setup_index < len(env.game.setup_order):
        seat = env.actor
        obs = env.observe(seat)
        view = obs["view"]
        if view["phase"] == "setup_settlement" and len(view["buildings"]) == 3:
            bot = sxp.base_v1_snake(3)
            _, record = bot.decide(view, obs["action_templates"])
            assert record["kind"] == "pair"
            verts = sorted(a["vertex"] for a in obs["action_templates"])
            sc = PairScorer(view, weights, verts)
            best = max(sc.pair[i, j] for i in range(len(verts)) for j in range(len(verts)) if not sc.block[i, j])
            assert record["score"] == pytest.approx(best, abs=1e-9)
            found += 1
        env.step(seat, room[seat].choose_action(obs))
    assert found == 1


# ---------------------------------------------------------------- setup x play cells

@pytest.mark.parametrize("mode,setup,plays,scenario", [
    ("sxpns", "v2_snake", ("room", "mcts"), "new-shores"),
    ("sxpns", "generic", ("room", "mcts"), "new-shores"),
    ("sxpbase", "v1_snake", ("tuned", "mcts", "classic"), "base"),
    ("sxpbase", "v1_myopic", ("tuned", "mcts", "classic"), "base"),
])
def test_setup_composite_setup_invariant_across_play(mode, setup, plays, scenario):
    """Setup decisions depend only on S: the same S under every P places the same opening."""
    runs = []
    for p in plays:
        factory = getattr(sxp, f"{mode}_{setup}__{p}")
        actions, _ = _setup_game(scenario, 81, [factory(90 + s) for s in range(4)])
        runs.append(actions)
    assert all(r == runs[0] for r in runs[1:])


def test_cells_registered_and_composite():
    names = [f"catan_engine.seafarers_base_sxp:{n}" for n in sxp.FACTORIES]
    assert len(names) == 5 * 2 + 2 * 3
    for name in names:
        mode, s, p = parse_cell(name)
        assert mode in ("sxpns", "sxpbase")
    bot = sxp.sxpns_v2_snake__mcts(3)
    assert isinstance(bot, SetupComposite)
    assert isinstance(bot.setup_policy, sea.SeaSnakeSetup) and bot.setup_policy.lookahead
    assert type(bot.play_policy).__name__ == "SearchPolicy"
    native = sxp.sxpns_v1_myopic__room(3)
    assert native.setup_policy is native.play_policy
    classic = sxp.sxpbase_v1_snake__classic(3)
    assert type(classic.play_policy).__name__ == "ExpansionBuilder"


def test_mode_guard():
    bot = sxp.sxpns_v2_snake__room(1)
    env = make_env("base", 4, board_seed=5, max_steps=50)
    obs = env.reset(seed=5)
    with pytest.raises(ValueError):
        bot.choose_action(obs)
    assert is_setup_decision(obs)


# ---------------------------------------------------------------- frozen bots

FROZEN = ("catan_engine.builder_params:port_route_tuned", "catan_engine.initial_placement_learned:learned_base_builder",
          "catan_engine.builder_models:ck_room_builder", "catan_engine.builder_models:ck_room_builder_full",
          "catan_engine.builder_models:ck_room_mcts",
          "catan_engine.setup_play_factorial:ns_learned__room", "catan_engine.setup_play_factorial:ns_generic__room")


def _git_blob(path):
    try:
        return subprocess.run(["git", "show", f"{BASE_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                              check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history unavailable")


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_bots_load_only_unchanged_modules(name):
    import os
    import sys
    seafarers = ":ns_" in name
    game = {"backend": "python", "scenario": "new-shores" if seafarers else "base", "players": 4,
            "cities_knights": "ck_" in name}
    script = ("import sys,json\nbaseline=frozenset(sys.modules)\nfrom catan_engine.experiments import probe_policy\n"
              f"print(json.dumps(probe_policy({name!r}, {game!r}, baseline)))")
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(ROOT / "src")})
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any(m.endswith(("initial_placement_seafarers_v2", "initial_placement_seafarers_v2_fit",
                               "seafarers_base_sxp", "setup_play_factorial_analysis")) for m in probe["modules"])
    checked = 0
    for module, path in probe["paths"].items():
        rel = Path(path).resolve().relative_to(ROOT)
        if rel.suffix != ".py":
            continue
        checked += 1
        if str(rel) in ("src/catan_engine/builder_models.py", "src/catan_engine/expansion_builder.py",
                        "src/catan_engine/expansion_cards.py", "src/catan_engine/experiments.py",
                        # 2026-12-08 rulebook fix: TD 4p gold/fields swap + no 6/8 on gold (bots unchanged)
                        "src/catan_engine/seafarers_maps.py"):
            continue
        assert hashlib.sha256(_git_blob(str(rel))).hexdigest() == probe["modules"][module], module
    assert checked > 10


# ---------------------------------------------------------------- specs

def _board_seeds(spec):
    base, count = spec["boards"]["seed"], spec["boards"]["count"]
    return {int(hashlib.sha256(f"{base}|board|{i}".encode()).hexdigest()[:12], 16) for i in range(count)}


def test_specs_fresh_seeds_and_cells():
    new, old = {}, {}
    for path in SPECS.glob("*.json"):
        spec = json.loads(path.read_text())
        if spec.get("boards", {}).get("mode") != "random":
            continue
        (new if path.stem in NEW_SPECS else old)[path.stem] = spec
    assert set(new) == set(NEW_SPECS)
    old_seeds = set().union(*(_board_seeds(s) for s in old.values()))
    old_bases = {s["boards"]["seed"] for s in old.values()}
    games = {}
    for name, spec in new.items():
        assert spec["boards"]["seed"] not in old_bases
        assert not (_board_seeds(spec) & old_seeds)
        assert spec["rules"]["players"] == 4 and spec["rules"]["domestic_trade"] is True
        assert spec["rules"]["max_steps"] == 5000 and spec["workers"] <= 3
        for cell in spec["lineup"]:
            module, _, factory = cell.rpartition(":")
            assert module == "catan_engine.seafarers_base_sxp" and factory in sxp.FACTORIES
        per_board = len(spec["lineup"])
        games[name] = spec["boards"]["count"] * per_board
    assert games == {NEW_SPECS[0]: 1440, NEW_SPECS[1]: 720, NEW_SPECS[2]: 1440}
    seeds = [new[n]["boards"]["seed"] for n in NEW_SPECS]
    assert seeds == [2026120541, 2026120542, 2026120543]


def test_seat_stats_from_box_score():
    from catan_engine.setup_play_factorial_analysis import _seat_stats
    row = {"stats": {"seats": [{"building": {"counts": {"ship": 3, "settlement": 2, "city": 1},
                                             "first_turn": {"ship": 40}},
                                "trading": {"bank_by_rate": {"3:1": {"trades": 2}, "4:1": {"trades": 5}}},
                                "dice": {"gold": {"received": {"production": 2, "discovery": 1}}},
                                "placements": {"ports": ["3:1"]}}]}}
    s = _seat_stats(row, 0, 4)
    assert s == {"first_ship_round": 10.0, "ships_built": 3, "gold_received": 3, "settlements_built": 2,
                 "cities_built": 1, "port_trades": 2, "port_trade_used": 1, "setup_port": 1}
    assert _seat_stats({}, 0, 4)["ships_built"] is None
