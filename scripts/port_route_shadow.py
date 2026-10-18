"""How often does a treated policy choose differently from its control on the control's own games?

Plays ``--games`` games per mode with the control in every seat. At each
decision a shadow treated policy (same seed per seat, same observations) also
chooses; disagreements are counted overall, on decisions offering a route
(setup_route/build_route), and on decisions offering a settlement site. The
shadow follows the control's trajectory, so a multi-step plan it commits to
(base Builder trade plans) can drift; this is a sanity count, not a measure of
strength.

    python scripts/port_route_shadow.py --games 6 --workers 6
    # Arm B (sea-access setup): another treated policy for the Seafarers modes
    python scripts/port_route_shadow.py --modes ns,fi --arm catan_engine.expansion_builder:sea_setup
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from catan_engine import headless

MODES = {
    "base": dict(scenario="base", cities_knights=False, control="builder",
                 arm="catan_engine.builder_params:port_route"),
    "ck": dict(scenario="base", cities_knights=True, control="catan_engine.expansion_builder:checkpoint_ck",
               arm="catan_engine.expansion_builder:port_route_ck"),
    "ns": dict(scenario="new-shores", cities_knights=False,
               control="catan_engine.expansion_builder:seafarers_marginal",
               arm="catan_engine.expansion_builder:port_route_seafarers"),
    "fi": dict(scenario="four-islands", cities_knights=False,
               control="catan_engine.expansion_builder:seafarers_marginal",
               arm="catan_engine.expansion_builder:port_route_seafarers"),
}
ROUTES = {"setup_route", "build_route"}
SITES = {"setup_settlement", "build_settlement"}
SETUP = {"setup_settlement"}


def play(task):
    mode, game_index, arm_override = task
    m = dict(MODES[mode], **({"arm": arm_override} if arm_override else {}))
    seed = 20261018 + game_index
    env = headless.make_env(m["scenario"], 4, cities_knights=m["cities_knights"], board_seed=seed)
    observation = env.reset(seed=seed)
    control = [headless.resolve_policy(m["control"])(seed * 1009 + s) for s in range(4)]
    arm = [headless.resolve_policy(m["arm"])(seed * 1009 + s) for s in range(4)]
    counts = Counter()
    while env.actor is not None:
        actor = env.actor
        action = control[actor].choose_action(observation)
        shadow = arm[actor].choose_action(observation)
        types = {a["type"] for a in observation["action_templates"]}
        if len(observation["action_templates"]) > 1:
            differs = action != shadow
            counts["decisions"] += 1
            counts["changed"] += differs
            for label, kinds in (("route", ROUTES), ("site", SITES), ("setup", SETUP)):
                if types & kinds:
                    counts[f"{label}_decisions"] += 1
                    counts[f"{label}_changed"] += differs
            if differs and (action["type"] in ROUTES or shadow["type"] in ROUTES):
                counts["changed_involving_route"] += 1
        observation = env.step(actor, action)["observation"]
    counts["games"] += 1
    return mode, dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--arm", default=None, help="treated policy for every chosen mode (default: per-mode arm A)")
    args = parser.parse_args()
    tasks = [(mode, i, args.arm) for mode in args.modes.split(",") for i in range(args.games)]
    totals = {mode: Counter() for mode in args.modes.split(",")}
    with ProcessPoolExecutor(args.workers) as pool:
        for mode, counts in pool.map(play, tasks):
            totals[mode].update(counts)
    report = {}
    for mode, c in totals.items():
        rate = lambda a, b: round(c[a] / c[b], 4) if c[b] else None  # noqa: E731
        report[mode] = {**c, "changed_rate": rate("changed", "decisions"),
                        "route_changed_rate": rate("route_changed", "route_decisions"),
                        "site_changed_rate": rate("site_changed", "site_decisions"),
                        "setup_changed_rate": rate("setup_changed", "setup_decisions")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
