#!/usr/bin/env python3
"""Drive the Python and Rust engines in lockstep and report the first divergence.

Both envs reset with the same seed/board and receive the same action each step,
chosen by the named policy from the Python-side observation. After every step
the script compares the full engine state (``rust_backend._initial_state`` of the
Python game against the native ``state()``), the chance stream, and the
observation *including dict key order*: Python policies iterate observation
dicts (the Builder sums hex production in ``layout.hexes`` order), so a sorted
native view can change floating-point ties and hence decisions while the engine
states still agree. The first differing step is printed with the differing
paths. Exit status 1 on any difference.

    PYTHONPATH=src python3 scripts/diff_backends.py --seed 102 --board-seed 502 --players 4
    PYTHONPATH=src python3 scripts/diff_backends.py --scenario new-shores --cities-knights --policy random
"""
from __future__ import annotations

import argparse
import json
import sys

from catan_engine.headless import make_env, resolve_policy
from catan_engine.rust_backend import _initial_state


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def diff_keys(a, b, prefix=""):
    """Paths whose canonical JSON differs, recursing into dicts and equal-length lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{prefix}{key} (missing on one side)")
            else:
                out.extend(diff_keys(a[key], b[key], f"{prefix}{key}."))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff_keys(x, y, f"{prefix}{i}."))
        return out
    if canonical(a) != canonical(b):
        return [prefix.rstrip(".")]
    return []


def order_paths(a, b, prefix=""):
    """Paths whose dict key order (or list element order) differs, values aside."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(f"{prefix}<keys> {list(a)[:8]} vs {list(b)[:8]}")
        for k in a:
            if k in b:
                out.extend(order_paths(a[k], b[k], f"{prefix}{k}."))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        if [canonical(x) for x in a] != [canonical(y) for y in b]:
            out.append(f"{prefix}<list order>")
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(order_paths(x, y, f"{prefix}{i}."))
    return out


def lockstep(seed, players, policies, *, scenario="base", board_seed=None, cities_knights=False,
             turn_rule="paired", max_steps=5000, on_step=None):
    """Yield nothing; return the first difference record or None after the game ends."""
    options = dict(board_seed=board_seed, max_steps=max_steps, cities_knights=cities_knights, turn_rule=turn_rule)
    py = make_env(scenario, players, backend="python", **options)
    ru = make_env(scenario, players, backend="rust", **options)
    obs_py, obs_ru = py.reset(seed=seed), ru.reset(seed=seed)
    agents = [resolve_policy(name)(seed * 1009 + seat) for seat, name in enumerate(policies)]
    step, last = 0, None
    while True:
        s_py, s_ru = _initial_state(py.game), json.loads(ru.game.native.state())
        # building_order/route_order are observation-level (checked below through key
        # order): Python's board.routes order is also perturbed by legality probes
        # (_can_move_ship, _open_route_edges) that pop and re-insert routes.
        state_diff = [p for p in diff_keys(s_py, s_ru)
                      if not p.startswith(("log", "initial_view", "building_order", "route_order"))]
        obs_diff = diff_keys(obs_py, obs_ru)
        order_diff = order_paths(obs_py, obs_ru)
        if state_diff or obs_diff or order_diff:
            return {"step": step, "turn": py.game.turn, "phase": py.game.phase, "last_action": last,
                    "state_diff": state_diff[:40], "observation_diff": obs_diff[:40],
                    "observation_order_diff": order_diff[:40]}
        if py.actor is None or ru.actor is None:
            if (py.actor, py.game.winner) != (ru.actor, ru.game.winner):
                return {"step": step, "state_diff": ["actor/winner"]}
            return None
        actor = py.actor
        action = agents[actor].choose_action(obs_py)
        last = {"player": actor, "step": step, "action": action}
        obs_py = py.step(actor, action)["observation"]
        obs_ru = ru.step(actor, action)["observation"]
        step += 1
        if on_step:
            on_step(step)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=102)
    parser.add_argument("--board-seed", type=int, default=None)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--policy", default="builder")
    parser.add_argument("--scenario", default="base")
    parser.add_argument("--cities-knights", action="store_true")
    parser.add_argument("--turn-rule", default="paired")
    args = parser.parse_args(argv)
    result = lockstep(args.seed, args.players, [args.policy] * args.players, scenario=args.scenario,
                      board_seed=args.board_seed, cities_knights=args.cities_knights, turn_rule=args.turn_rule)
    if result is None:
        print("no divergence: states, chance stream and observations (including key order) agree")
        return 0
    print(json.dumps(result, indent=1))
    return 1


if __name__ == "__main__":
    sys.exit(main())
