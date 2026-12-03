"""Room-layer speed benchmark: ms of room overhead per bot action, measured through the server's own code.

Each game is created with ``RoomApplication.create`` with an autosave directory (as ``seafarers_server`` runs),
filled with Builder bots, started, and driven by ``Room._pump_bots`` (all-bot) or by a scripted human seat 0
acting through ``Room.act`` with a Builder of its own (``--human``). The paced timer is disabled.

Reported per game: bot moves, wall and CPU seconds inside ``start``/``_pump_bots``/``act`` (human decision
time excluded), ms per bot move, autosave records written, and a hash of the final packed game so runs
before and after a change can be compared for identical results. ``--profile FILE`` writes a cProfile dump.

    PYTHONPATH=src python scripts/room_speed_bench.py --scenario fog-islands --players 4 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from catan_engine.builder_models import playable_builder
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_saves import MatchStore, pack_game
from catan_engine.seafarers_server import RoomApplication


def final_hash(game) -> str:
    return hashlib.sha256(json.dumps(pack_game(game), sort_keys=True, default=str).encode()).hexdigest()[:16]


def play(scenario, players, seed, expansions, *, human=False, backend="python", profiler=None, max_moves=20000,
         save_root=None):
    if save_root is not None:
        Path(save_root).mkdir(parents=True, exist_ok=True)
    save_dir = Path(tempfile.mkdtemp(prefix="room-speed-", dir=save_root))
    try:
        app = RoomApplication(save_dir=save_dir, backend=backend, jev_available=False)
        room, host = app.create({"scenario_id": scenario, "player_count": players, "seed": seed,
                                 "expansions": expansions, "name": "Bench"})
        room.fill_bots(host, room.revision, policy="builder")
        if not human:
            room.seats[0].update(bot=True, ready=True, bot_policy="builder")
        room.configure(host, {"revision": room.revision, "ready": True})
        room._schedule_bots = lambda delay: None
        bot_count = [0]
        original_event = room._action_event

        def counted(message, player, *args, **kwargs):
            if room.seats[player]["bot"]:
                bot_count[0] += 1
            return original_event(message, player, *args, **kwargs)
        room._action_event = counted
        me = playable_builder(scenario, expansions, seed + 1000) if human else None
        wall = cpu = 0.0
        human_moves = 0

        def timed(fn, *args):
            nonlocal wall, cpu
            if profiler:
                profiler.enable()
            w, c = time.perf_counter(), time.process_time()
            try:
                return fn(*args)
            finally:
                wall += time.perf_counter() - w
                cpu += time.process_time() - c
                if profiler:
                    profiler.disable()

        timed(room.start, host, room.revision)
        loops = 0
        while room.game.winner is None and loops < max_moves:
            loops += 1
            assert not room.bot_error, room.bot_error
            if human and 0 in room._acting_players():
                action = me.choose_action(bot_observation(room.game, 0))
                timed(room.act, host, action, room.revision)
                human_moves += 1
            else:
                if timed(room._pump_bots) == 0 and not (human and 0 in room._acting_players()):
                    raise RuntimeError("stalled")
        code = room.code
        records = sum(1 for _ in MatchStore.records(app.save_store.path(code)))
        revision = room.revision
        bot_moves = bot_count[0]
        result = {"scenario": scenario, "players": players, "seed": seed, "expansions": expansions,
                  "human": human, "backend": backend, "winner": room.game.winner, "turn": room.game.turn,
                  "revision": revision, "bot_moves": bot_moves, "human_moves": human_moves,
                  "records": records, "wall_s": round(wall, 3), "cpu_s": round(cpu, 3),
                  "ms_per_bot_move": round(1000 * wall / max(bot_moves, 1), 2),
                  "cpu_ms_per_bot_move": round(1000 * cpu / max(bot_moves, 1), 2),
                  "final_hash": final_hash(room.game)}
        app.close()
        # The saved file must restore exactly the final position.
        app = RoomApplication(save_dir=save_dir, backend=backend, jev_available=False)
        result["restore_exact"] = final_hash(app.get(code).game) == result["final_hash"]
        app.close()
        return result
    finally:
        shutil.rmtree(save_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="fog-islands")
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--ck", action="store_true", help="add Cities & Knights")
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--backend", default="python")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--save-root", type=Path, default=Path("work/room-speed/saves"),
                        help="autosave parent directory; keep it on a real disk (the server default is work/)")
    args = parser.parse_args()
    profiler = cProfile.Profile() if args.profile else None
    expansions = ["cities_knights"] if args.ck else []
    for seed in args.seeds:
        result = play(args.scenario, args.players, seed, expansions, human=args.human, backend=args.backend,
                      profiler=profiler, save_root=args.save_root)
        result["label"] = args.label
        line = json.dumps(result)
        print(line, flush=True)
        if args.out:
            with args.out.open("a") as stream:
                stream.write(line + "\n")
    if profiler:
        profiler.dump_stats(args.profile)


if __name__ == "__main__":
    main()
