"""Base setup v2 (BasePairScorer, BaseSnakeSetup, base-builder-v2), the setup arena, frozen bots and E1-E4 specs."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import pytest

from catan_engine import initial_placement as ip
from catan_engine import initial_placement_base_v2 as bv2
from catan_engine import initial_placement_snake as snake
from catan_engine.headless import make_env

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "experiments" / "specs"
BASE_COMMIT = "079d5c0"  # branch point (ck-setup-and-anatomy)
NEW_SPECS = ("setup-trade-base4p-notrade", "setup-trade-base3p-notrade", "setup-trade-base4p-trade",
             "setup-trade-ck4p-factorial", "setup-trade-ck4p-alltrade", "setup-trade-ck3p-alltrade")


def _positions(board_seed, players=4, ck=False):
    env = make_env("base", players, cities_knights=ck, board_seed=board_seed, max_steps=400)
    env.reset(seed=board_seed)
    rng = random.Random(board_seed)
    while env.game.phase in ip.SETUP_TYPES:
        seat = env.actor
        obs = env.observe(seat)
        if obs["action_templates"][0]["type"] == "setup_settlement":
            yield seat, obs
        env.step(seat, rng.choice(obs["action_templates"]))


@pytest.mark.parametrize("ck", [False, True])
def test_base_pair_scorer_matches_training_features(ck):
    rng = random.Random(11)
    worst, checked = 0.0, 0
    for board in range(4):
        weights = {f: rng.uniform(-1, 1) for f in bv2.BASE_V2_FEATURES}
        for seat, obs in _positions(700 + board, ck=ck):
            view = obs["view"]
            legal = [a["vertex"] for a in obs["action_templates"]]
            mine = [v for v, b in view["buildings"].items() if b["owner"] == seat]
            sc = bv2.BasePairScorer(view, weights, sorted(set(legal) | set(mine)))
            for v in legal:
                slow = bv2.score(weights, bv2.opening_features_base_v2(view, v))
                k = sc.index[v]
                fast = sc.single[k] if not mine else sc.pair[sc.index[mine[0]], k]
                worst = max(worst, abs(slow - fast))
                checked += 1
    assert checked > 500 and worst < 1e-12


def test_base_scorer_without_extras_equals_v2_scorer():
    weights = snake.load_weights_v2("base-builder", "base")["weights"]
    for seat, obs in _positions(42):
        view = obs["view"]
        verts = sorted({a["vertex"] for a in obs["action_templates"]}
                       | {v for v, b in view["buildings"].items() if b["owner"] == seat})
        a, b = snake.PairScorer(view, weights, verts), bv2.BasePairScorer(view, weights, verts)
        assert (a.S == b.S).all()


def test_expansion_sites_reference():
    seat, obs = next(_positions(5))
    view = obs["view"]
    v = obs["action_templates"][0]["vertex"]
    land, adj = bv2._land_and_adjacency(view)
    dist = {v: 0}
    frontier = [v]
    for d in (1, 2):
        frontier = [u for x in frontier for u in adj[x] if u not in dist]
        for u in frontier:
            dist.setdefault(u, d)
    assert bv2.expansion_sites(view, [v]) == sum(1 for u, d in dist.items() if d == 2 and u in land)


def test_base_v2_weights_file():
    data = bv2.load_weights_base_v2("base-builder-v2", "base")
    assert data["version"] == bv2.BASE_V2_VERSION and set(data["weights"]) <= set(bv2.BASE_V2_FEATURES)
    assert set(data["weights"]) & set(bv2.BASE_V2_EXTRA)
    assert data["selection"]["oof_vs_v1_ci95"][0] > 0
    with pytest.raises(ValueError):
        snake.load_weights_v2("base-builder-v2", "base")  # the v2 loader (frozen bots' module) refuses version 3
    with pytest.raises(ValueError):
        bv2.load_weights_base_v2("base-builder-v2", "ck")


def test_base_v2_factories_play_a_full_game_and_guard_mode():
    agents = [bv2.base_v2_snake(s) if s % 2 else bv2.base_v2_myopic(s) for s in range(4)]
    env = make_env("base", 4, board_seed=17, max_steps=5000)
    obs = env.reset(seed=17)
    while env.actor is not None:
        obs = env.step(env.actor, agents[env.actor].choose_action(obs))["observation"]
    assert env.game.winner is not None and all(len(a.log) == 2 for a in agents)
    ck = make_env("base", 4, cities_knights=True, board_seed=3, max_steps=200).reset(seed=3)
    with pytest.raises(ValueError):
        bv2.base_v2_snake(1).choose_action(ck)


def test_base_trade_factories_trade_in_base():
    from catan_engine import setup_trade as st
    agents = [getattr(st, n)(s) for s, n in enumerate(("base_generic__tuned__trade", "port_route_tuned__trade",
                                                         "base_v1_snake__trade", "base_v2_snake__trade"))]
    env = make_env("base", 4, board_seed=23, max_steps=5000)
    obs = env.reset(seed=23)
    accepted = 0
    while env.actor is not None:
        action = agents[env.actor].choose_action(obs)
        accepted += action["type"] == "accept_trade"
        obs = env.step(env.actor, action)["observation"]
    assert env.game.winner is not None and accepted > 0


def test_setup_arena_500_boards_under_10_seconds(tmp_path):
    from catan_engine.measure.setup_arena import setup_arena
    started = time.perf_counter()
    r = setup_arena(["catan_engine.initial_placement_snake:base_v1_snake",
                     "catan_engine.initial_placement_base_v2:base_v2_snake",
                     "catan_engine.initial_placement_base_v2:base_v2_myopic"], boards=500, workers=4, out=tmp_path)
    assert time.perf_counter() - started < 10.0
    assert r["drafts"] == 500 and r["seat_openings"] == 1500
    rows = [json.loads(x) for x in (tmp_path / "drafts.jsonl").read_text().splitlines()]
    assert all(len(x["placements"]) == 2 for x in rows)
    assert all(abs(sum(x["share:base-builder-v2"] for x in rows if x["board"] == b) - 1) < 1e-9 for b in range(5))
    # rotate seating: every policy holds every setup position equally often over 3k boards
    from collections import Counter
    c = Counter((x["policy"], x["position"]) for x in rows if x["board"] < 498)
    assert len(set(c.values())) == 1


def test_setup_arena_ck_matches_snake_turnaround_rule(tmp_path):
    from catan_engine.measure.setup_arena import setup_arena
    r = setup_arena(["catan_engine.builder_models:ck_room_builder_full",
                     "catan_engine.initial_placement_snake:ck_v2_snake",
                     "catan_engine.initial_placement_snake:ck_v2_myopic",
                     "catan_engine.initial_placement_snake:ck_v1_snake"], ck=True, boards=40, workers=2)
    # SnakeSetup's exact turn-around pair never swaps city and settlement under its own (v2) weights
    assert r["policies"]["catan_engine.initial_placement_snake:ck_v2_snake"]["swap_error_turnaround"][0] == 0.0


FROZEN = ("catan_engine.builder_models:ck_room_builder", "catan_engine.builder_models:ck_room_builder_full",
          "catan_engine.builder_models:ck_room_mcts", "catan_engine.initial_placement_learned:learned_ck_builder",
          "catan_engine.initial_placement_learned:learned_base_builder",
          "catan_engine.builder_params:port_route_tuned", "catan_engine.initial_placement_snake:base_v1_snake",
          "catan_engine.initial_placement_snake:ck_v2_snake",
          "catan_engine.setup_play_factorial:base_generic__tuned")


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
    ck = not any(k in name for k in ("base_builder", "port_route", "base_v1", "base_generic"))
    game = {"backend": "python", "scenario": "base", "players": 4, "cities_knights": ck}
    script = ("import sys,json\nbaseline=frozenset(sys.modules)\nfrom catan_engine.experiments import probe_policy\n"
              f"print(json.dumps(probe_policy({name!r}, {game!r}, baseline)))")
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(ROOT / "src")})
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any(m.endswith(("ck_trader", "initial_placement_base_v2", "setup_trade", "setup_arena", "proxy"))
                   for m in probe["modules"])
    checked = 0
    for module, path in probe["paths"].items():
        rel = Path(path).resolve().relative_to(ROOT)
        if rel.suffix != ".py":
            continue
        checked += 1
        # Modules intentionally extended on bot-integration (Carbon v2 / dynamics / experiments) are exempt post-merge.
        if str(rel) in ("src/catan_engine/builder_models.py", "src/catan_engine/expansion_builder.py",
                        "src/catan_engine/expansion_cards.py", "src/catan_engine/experiments.py",
                        # 2026-12-08 rulebook fix: TD 4p gold/fields swap + no 6/8 on gold (bots unchanged)
                        "src/catan_engine/seafarers_maps.py"):
            continue
        assert hashlib.sha256(_git_blob(str(rel))).hexdigest() == probe["modules"][module], module
    assert checked > 10


def test_trader_module_is_byte_identical_to_branch_point():
    assert (ROOT / "src/catan_engine/trader.py").read_bytes() == _git_blob("src/catan_engine/trader.py")


def _board_seeds(spec):
    base, count = spec["boards"]["seed"], spec["boards"]["count"]
    return {int(hashlib.sha256(f"{base}|board|{i}".encode()).hexdigest()[:12], 16) for i in range(count)}


def test_new_specs_use_fresh_board_seeds():
    new, old = {}, {}
    for path in SPECS.glob("*.json"):
        spec = json.loads(path.read_text())
        if spec.get("boards", {}).get("mode") != "random":
            continue
        if path.stem.startswith(("dynamic-", "carbon-")):
            continue
        (new if path.stem in NEW_SPECS else old)[path.stem] = spec
    assert set(new) == set(NEW_SPECS)
    old_seeds = set().union(*(_board_seeds(s) for s in old.values()))
    assert any(name.startswith("ip-") for name in old)  # includes the ip-base-builder training boards
    for name, spec in new.items():
        assert 2026120521 <= spec["boards"]["seed"] <= 2026120529
        assert not _board_seeds(spec) & old_seeds, name
    # E2 deliberately replays E1a's boards and dice
    assert new["setup-trade-base4p-trade"]["boards"] == new["setup-trade-base4p-notrade"]["boards"]
    others = [s for n, s in new.items() if n != "setup-trade-base4p-trade"]
    assert len({s["boards"]["seed"] for s in others}) == len(others)
