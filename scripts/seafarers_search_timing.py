"""Per-decision cost of the Seafarers rollout search (docs/benchmarks/seafarers-search-2026-11-30.md).

Plays games of 2 search seats vs 2 room Builders and reports, for the search seats, the wall time of every
searched decision (median, p95, max), the share of the search seats' decisions that were searched, how often the
search changed the Builder's choice, and unsupported positions. Timing depends on machine load.

    PYTHONHASHSEED=0 PYTHONPATH=src python scripts/seafarers_search_timing.py --scenario new-shores --games 4
"""
import argparse
from collections import Counter
import json
import statistics
import time

from catan_engine.expansion_builder import seafarers_explore
from catan_engine.headless import make_env
from catan_engine.seafarers_search import SearchBuilder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='new-shores')
    parser.add_argument('--games', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026113090)
    parser.add_argument('--options', default='{}', help='JSON SearchBuilder options')
    parser.add_argument('--players', type=int, default=4, choices=(3, 4))  # the search supports 3-4 players
    parser.add_argument('--search-seats', type=int, default=2, help='seats 0..N-1 search, the rest are room Builders')
    args = parser.parse_args()
    options = json.loads(args.options)
    seconds, stats, decisions, game_seconds = [], Counter(), 0, []
    for g in range(args.games):
        board_seed = args.seed + g if args.scenario in ('new-shores', 'four-islands') else None
        env = make_env(args.scenario, args.players, board_seed=board_seed)
        env.reset(seed=args.seed + g)
        searchers = range(args.search_seats)
        bots = [SearchBuilder(args.seed + g + i, **options) if i in searchers else seafarers_explore(i)
                for i in range(args.players)]
        start = time.perf_counter()
        while not env.terminated and not env.truncated:
            actor = env.actor
            if actor in searchers:
                decisions += 1
            env.step(actor, bots[actor].choose_action(env.observe(actor)))
        game_seconds.append(time.perf_counter() - start)
        for bot in bots[:args.search_seats]:
            seconds += bot.decision_seconds
            stats.update(bot.stats)
    seconds.sort()
    if not seconds:
        print(json.dumps(dict(scenario=args.scenario, games=args.games, options=options, searched=0,
                              search_seat_decisions=decisions, stats=dict(stats))))
        return
    q = statistics.quantiles(seconds, n=20) if len(seconds) > 1 else seconds * 19
    print(json.dumps(dict(scenario=args.scenario, players=args.players, games=args.games, options=options,
                          searched=len(seconds), search_seat_decisions=decisions,
                          median_s=round(statistics.median(seconds), 3), p95_s=round(q[18], 3),
                          max_s=round(seconds[-1], 3), mean_game_s=round(statistics.mean(game_seconds), 1),
                          stats=dict(stats)), indent=1))


if __name__ == '__main__':
    main()
