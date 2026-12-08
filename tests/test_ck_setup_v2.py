"""Setup v2: extended features, the exact vectorized opening scorer, SnakeSetup, frozen bots, spec seeds."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

import numpy as np
import pytest

from catan_engine import initial_placement as ip
from catan_engine import initial_placement_learned as learned
from catan_engine import initial_placement_snake as snake
from catan_engine.headless import make_env

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "experiments" / "specs"
NEW_SPECS = ("ck-setup-v2-4p-2026-12-05", "ck-setup-v2-3p-2026-12-05", "ck-setup-v2-play-transfer-4p-2026-12-05",
             "base-snake-setup-3p-2026-12-05", "base-snake-setup-4p-2026-12-05")
BASE_COMMIT = "198f4a9"


def _weights(mode, weights, version=2):
    return {"format": learned.WEIGHTS_FORMAT, "version": version, "name": "test", "mode": mode, "weights": weights}


def _setup_positions(ck, board_seed, players=4, chooser=None, rng=None):
    """Yield (env, seat, observation) at every setup_settlement decision; others answered randomly."""
    env = make_env("base", players, cities_knights=ck, board_seed=board_seed, max_steps=400)
    env.reset(seed=board_seed)
    rng = rng or random.Random(board_seed)
    while env.game.phase in ip.SETUP_TYPES:
        seat = env.actor
        obs = env.observe(seat)
        templates = obs["action_templates"]
        if templates[0]["type"] == "setup_settlement":
            yield env, seat, obs
            action = chooser(seat, obs) if chooser else rng.choice(templates)
        else:
            action = rng.choice(templates)
        env.step(seat, action)


def _fast(scorer, view, vertex):
    seat = view["you"]["id"]
    mine = [v for v, b in view["buildings"].items() if b["owner"] == seat]
    k = scorer.index[vertex]
    return scorer.single[k] if not mine else scorer.pair[scorer.index[mine[0]], k]


@pytest.mark.parametrize("ck", [True, False])
def test_fast_scorer_matches_training_features(ck):
    rng = random.Random(5)
    worst = 0.0
    for board in range(4):
        weights = {f: rng.uniform(-1, 1) for f in snake.V2_FEATURES}
        for _, seat, obs in _setup_positions(ck, 900 + board):
            view = obs["view"]
            legal = [a["vertex"] for a in obs["action_templates"]]
            mine = [v for v, b in view["buildings"].items() if b["owner"] == seat]
            scorer = snake.PairScorer(view, weights, sorted(set(legal) | set(mine)))
            for vertex in legal:
                slow = snake.score(weights, snake.opening_features_v2(view, vertex))
                worst = max(worst, abs(slow - _fast(scorer, view, vertex)))
    assert worst < 1e-12


def test_v1_weights_reproduce_learned_setup_scores():
    weights = learned.load_weights("ck-builder", "ck")["weights"]
    worst = 0.0
    for _, seat, obs in _setup_positions(True, 77):
        view = obs["view"]
        legal = [a["vertex"] for a in obs["action_templates"]]
        mine = [v for v, b in view["buildings"].items() if b["owner"] == seat]
        scorer = snake.PairScorer(view, weights, sorted(set(legal) | set(mine)))
        for vertex in legal:
            slow = learned.score(weights, learned.opening_features(view, vertex))
            worst = max(worst, abs(slow - _fast(scorer, view, vertex)))
    assert worst < 1e-12


def test_extended_features_starting_hand_matches_engine_grant():
    """start_<r> = the cards the engine grants for the second placement (Base: settlement 2, C&K: the city)."""
    for ck in (True, False):
        env = make_env("base", 4, cities_knights=ck, board_seed=31, max_steps=400)
        env.reset(seed=31)
        rng = random.Random(31)
        placements = {s: [] for s in range(4)}
        routes = {s: [] for s in range(4)}
        while env.game.phase in ip.SETUP_TYPES:
            seat = env.actor
            action = rng.choice(env.observe(seat)["action_templates"])
            if action["type"] == "setup_settlement":
                placements[seat].append(action["vertex"])
            else:
                routes[seat].append((action["edge"], action["kind"]))
            env.step(seat, action)
        for seat in range(4):
            f = snake.extended_features(env.observe(seat)["view"], seat, placements[seat], routes[seat])
            hand = env.game.players[seat].resources
            for r in ip.RESOURCES:
                assert f[f"start_{r}"] == {k.name.lower(): v for k, v in hand.items()}[r]


def test_myopic_snake_setup_makes_learned_setup_decisions():
    for board in range(3):
        runs = []
        for make in (lambda s: learned.LearnedSetup(None, s, "ck-builder", mode="ck"),
                     lambda s: snake.SnakeSetup(None, s, "ck-builder", mode="ck", lookahead=False)):
            agents = [make(s) for s in range(4)]
            chosen = []
            chooser = lambda seat, obs: agents[seat].choose_action(obs)
            for _, seat, obs in _setup_positions(True, 500 + board, chooser=chooser):
                pass
            chosen = [[entry["vertex"] for entry in a.log] for a in agents]
            runs.append(chosen)
        assert runs[0] == runs[1]


def _turnaround_states(boards, ck=True, players=4):
    """(view, templates) for the turn-around seat after the other seats placed by LearnedSetup ck-builder."""
    for board in range(boards):
        agents = [learned.LearnedSetup(None, s, "ck-builder", mode="ck" if ck else "base") for s in range(players)]
        for env, seat, obs in _setup_positions(ck, 7000 + board, players,
                                               chooser=lambda s, o: agents[s].choose_action(o)):
            if len(obs["view"]["buildings"]) == players - 1:
                yield obs["view"], obs["action_templates"]
                break


def _pair_outcome(view, weights, v1):
    """(score of v1 + best legal second placement, swapped score) under ``weights``."""
    legal = [v for v in (a for a in view["_legal"])]
    scorer = snake.PairScorer(view, weights, sorted(legal))
    i = scorer.index[v1]
    mask = np.array([True] * len(scorer.vertices)) & ~scorer.block[i]
    j = int(np.argmax(np.where(mask, scorer.pair[i], -np.inf)))
    return scorer.pair[i, j], scorer.pair[j, i]


def test_turnaround_seat_never_swaps_and_never_scores_worse():
    weights = learned.load_weights("ck-builder", "ck")["weights"]
    swaps = {"learned": 0, "snake": 0}
    worse = boards = 0
    for view, templates in _turnaround_states(50):
        boards += 1
        view = {**view, "_legal": [a["vertex"] for a in templates]}
        picks = {"learned": learned.LearnedSetup(None, 1, "ck-builder", mode="ck").choose_action(
                     {"view": view, "action_templates": templates})["vertex"],
                 "snake": snake.SnakeSetup(None, 1, "ck-builder", mode="ck").choose_action(
                     {"view": view, "action_templates": templates})["vertex"]}
        values = {}
        for name, v1 in picks.items():
            value, swapped = _pair_outcome(view, weights, v1)
            values[name] = value
            swaps[name] += swapped > value + 1e-9
        worse += values["snake"] < values["learned"] - 1e-9
    assert boards == 50
    assert swaps["snake"] == 0 and worse == 0
    assert swaps["learned"] > 0  # the myopic rule does put its settlement on the better city spot sometimes


def _reference_snake_value(view, legal, weights, v1, n, b):
    """Set-based re-implementation of the snake simulation for one candidate (independent of snake_values)."""
    vertices = sorted(set(legal))
    sc = snake.PairScorer(view, weights, vertices)
    nb = {v: set() for v in vertices}
    for e in view["layout"]["edges"].values():
        if e["a"] in nb and e["b"] in nb:
            nb[e["a"]].add(e["b"])
            nb[e["b"]].add(e["a"])
    open_ = set(legal) - {v1} - nb[v1]
    pick = lambda pool, key: max(sorted(pool), key=key)  # first maximum in vertex order (np.argmax)
    firsts = []
    for _ in range(b + 1, n - 1):
        u = pick(open_, lambda v: sc.single[sc.index[v]])
        firsts.append(u)
        open_ -= {u} | nb[u]
    pairs = [(x, y) for x in sorted(open_) for y in sorted(open_) if x != y and y not in nb[x]]
    u1, u2 = max(pairs, key=lambda p: sc.pair[sc.index[p[0]], sc.index[p[1]]])
    open_ -= {u1, u2} | nb[u1] | nb[u2]
    for u in reversed(firsts):
        w2 = pick(open_, lambda v, u=u: sc.pair[sc.index[u], sc.index[v]])
        open_ -= {w2} | nb[w2]
    return max(sc.pair[sc.index[v1], sc.index[v]] for v in open_)


def test_snake_simulation_matches_set_based_reference():
    weights = snake.load_weights_v2("ck-builder", "ck")["weights"]
    checked = 0
    for _, seat, obs in _setup_positions(True, 4242):
        view = obs["view"]
        b = len(view["buildings"])
        if b >= 3:
            break
        legal = [a["vertex"] for a in obs["action_templates"]]
        sc = snake.PairScorer(view, weights, sorted(legal))
        mask = np.ones(len(sc.vertices), bool)
        values = snake.snake_values(sc, mask, 4, b)
        for v1 in legal[::7]:
            assert abs(values[sc.index[v1]] - _reference_snake_value(view, legal, weights, v1, 4, b)) < 1e-9
            checked += 1
    assert checked >= 15


def test_snake_setup_speed():
    weights = snake.load_weights_v2("ck-builder-v2", "ck")
    agent = snake.SnakeSetup(None, 3, weights, mode="ck")
    times = []
    for board in range(6):
        for _, seat, obs in _setup_positions(True, 8100 + board):
            _, record = agent.decide(obs["view"], obs["action_templates"])
            times.append(record["seconds"])
    assert statistics.median(times) < 0.015  # ~2-3 ms on the dev machine; generous for loaded CI


def test_v2_weights_file_and_loaders():
    data = snake.load_weights_v2("ck-builder-v2", "ck")
    assert data["version"] == 2 and set(data["weights"]) <= set(snake.V2_FEATURES)
    assert set(data["weights"]) - set(learned.SCORED_FEATURES)  # it does use v2 features
    assert set(data["support"]) >= set(learned.SUPPORT_FEATURES)
    for path in sorted(learned.WEIGHTS_DIR.glob("*.json")):  # every shipped file loads via its schema loader
        meta = json.loads(path.read_text())
        if meta["mode"] == "seafarers" and meta["version"] == 2:  # Seafarers v2 schema: its own loader
            from catan_engine.initial_placement_seafarers_v2 import load_sea_weights
            load_sea_weights(path, "seafarers")
        elif meta["version"] in snake.WEIGHTS_VERSIONS:  # version 3 (Base v2) files: initial_placement_base_v2
            snake.load_weights_v2(path, meta["mode"])
    with pytest.raises(ValueError):
        learned.load_weights("ck-builder-v2", "ck")  # v1 loader refuses the v2 schema
    with pytest.raises(ValueError):
        snake.load_weights_v2(_weights("ck", {"bogus": 1.0}))
    with pytest.raises(ValueError):
        snake.load_weights_v2(_weights("ck", {"start_wool": 1.0}, version=1))  # v1 files keep the v1 schema


def test_factories_build_and_guard_mode():
    for name in ("ck_v1_snake", "ck_v2_myopic", "ck_v2_snake", "ck_v2_snake_mcts", "base_v1_snake"):
        bot = getattr(snake, name)(7)
        assert isinstance(bot, snake.SnakeSetup)
    env = make_env("base", 4, board_seed=3, max_steps=200)
    obs = env.reset(seed=3)
    with pytest.raises(ValueError):
        snake.ck_v2_snake(1).choose_action(obs)
    with pytest.raises(ValueError):
        snake.SnakeSetup(None, 1, "ck-builder", mode="seafarers")


def test_v2_snake_plays_a_full_game():
    agents = [snake.ck_v2_snake(s) if s % 2 else snake.ck_v1_snake(s) for s in range(4)]
    env = make_env("base", 4, cities_knights=True, board_seed=12, max_steps=3000)
    obs = env.reset(seed=12)
    steps = 0
    while env.actor is not None and steps < 3000:
        obs = env.step(env.actor, agents[env.actor].choose_action(obs))["observation"]
        steps += 1
    assert steps > 50 and all(len(a.log) == 2 for a in agents)


FROZEN = ("catan_engine.builder_models:ck_room_builder", "catan_engine.builder_models:ck_room_builder_full",
          "catan_engine.builder_models:ck_room_mcts", "catan_engine.initial_placement_learned:learned_ck_builder",
          "catan_engine.initial_placement_learned:learned_base_builder",
          "catan_engine.builder_params:port_route_tuned")


def _git_blob(path):
    try:
        return subprocess.run(["git", "show", f"{BASE_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                              check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history unavailable")


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_bots_load_only_unchanged_modules(name):
    """policy_hash hashes every module a policy loads: unchanged sources => unchanged hash and behaviour."""
    import os
    import sys
    game = {"backend": "python", "scenario": "base", "players": 4,
            "cities_knights": "base_builder" not in name and "port_route" not in name}
    script = ("import sys,json\nbaseline=frozenset(sys.modules)\nfrom catan_engine.experiments import probe_policy\n"
              f"print(json.dumps(probe_policy({name!r}, {game!r}, baseline)))")
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(ROOT / "src")})
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any(m.endswith(("initial_placement_snake", "initial_placement_v2_fit", "setup_anatomy"))
                   for m in probe["modules"])
    checked = 0
    for module, path in probe["paths"].items():
        rel = Path(path).resolve().relative_to(ROOT)
        if rel.suffix != ".py":  # the locally built native extension is not tracked (rebuilt per checkout)
            continue
        checked += 1
        if str(rel) in ("src/catan_engine/builder_models.py", "src/catan_engine/expansion_builder.py",
                        "src/catan_engine/expansion_cards.py", "src/catan_engine/experiments.py",
                        # 2026-12-08 rulebook fix: TD 4p gold/fields swap + no 6/8 on gold (bots unchanged)
                        "src/catan_engine/seafarers_maps.py"):
            continue
        assert hashlib.sha256(_git_blob(str(rel))).hexdigest() == probe["modules"][module], module
    assert checked > 10


def _board_seeds(spec):
    base, count = spec["boards"]["seed"], spec["boards"]["count"]
    return {int(hashlib.sha256(f"{base}|board|{i}".encode()).hexdigest()[:12], 16) for i in range(count)}


def test_new_specs_use_disjoint_board_seeds():
    new, old = {}, {}
    for path in SPECS.glob("*.json"):
        spec = json.loads(path.read_text())
        if spec.get("boards", {}).get("mode") != "random":
            continue
        if path.stem.startswith(("dynamic-", "carbon-")):
            continue
        (new if path.stem in NEW_SPECS else old)[path.stem] = spec
    assert set(new) == set(NEW_SPECS)
    assert any(name.startswith("ip-") for name in old)
    old_seeds = set().union(*(_board_seeds(s) for s in old.values()))
    old_bases = {s["boards"]["seed"] for s in old.values()}
    for name, spec in new.items():
        assert str(spec["boards"]["seed"]).startswith("20261205")
        assert spec["boards"]["seed"] not in old_bases
        assert not (_board_seeds(spec) & old_seeds), name
    seeds = [_board_seeds(s) for s in new.values()]
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            assert not (seeds[i] & seeds[j])
