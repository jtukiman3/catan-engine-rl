"""Catanatron (pinned external engine) games for the Builder tuning study.

Run with the isolated interpreter work/external-benchmark-20261005/venv/bin/python
and PYTHONHASHSEED=0. Reuses the 2026-10-05 adapter unchanged
(scripts/benchmark_external_catan.py: public-information wrapper around the
upstream ValueFunction/AlphaBeta players, frozen Builder source) and the seeded
board generation of scripts/benchmark_player_counts.py (board from
``CatanMap.from_template(BASE_MAP_TEMPLATE, Random(seed))``, game seed
``seed + 100000000``, Builder policy seed ``seed * 7 + seat``). The focal seat's
Builder is replaced by this checkout's ``builder_params.ParamBuildPolicy`` loaded
onto the frozen package (builder.py/builder_features.py there are byte-identical
to this checkout's, checked at start-up).

    batch TASKS.jsonl OUT.jsonl [--workers N] [--verify]

Each task: {"id", "seed", "count", "seat", "opponent": "value"|"alphabeta",
"early": {...} | null (default Builder), "late": {...} | null}. Output rows are
written in task order.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_external_catan as base  # noqa: E402  (puts the frozen source on sys.path)
import benchmark_player_counts as counts  # noqa: E402

TREE = Path(__file__).resolve().parents[1]
FROZEN = base.WORK / "source/src/catan_engine"
for name in ("builder.py", "builder_features.py"):
    if (FROZEN / name).read_bytes() != (TREE / "src/catan_engine" / name).read_bytes():
        raise SystemExit(f"frozen {name} differs from this checkout's; the transfer assumption fails")
_spec = importlib.util.spec_from_file_location("catan_engine.builder_params", TREE / "src/catan_engine/builder_params.py")
params = importlib.util.module_from_spec(_spec)
sys.modules["catan_engine.builder_params"] = params
_spec.loader.exec_module(params)
assert params.BuildPolicy is base.BuildPolicy


def play(task, verify=False):
    seed, n, seat, opponent = task["seed"], task["count"], task["seat"], task["opponent"]
    game = counts.make_game(seed, n, seat, opponent)
    focal = game.state.players[seat]
    assert isinstance(focal, base.BuilderPlayer)
    if task.get("early") is not None:
        focal.policy = params.ParamBuildPolicy(seed * 7 + seat, task["early"], task.get("late"))
    initial = game.copy() if verify else None
    actions, step, started = Counter(), 0, time.monotonic()
    discards, ends = 0, []
    while game.winning_color() is None and game.state.num_turns < 500 and step < 5000:
        s = game.state
        p = s.current_player()
        mine = s.current_player_index == seat
        rng = game.random.getstate()
        if isinstance(p, base.BuilderPlayer):
            chosen = p.decide(game, game.playable_actions)
        else:
            sample = base.public_world(game, p.color, seed * 1000003 + step * 17 + 911)
            chosen = p.decide(sample, sample.playable_actions)
        assert game.random.getstate() == rng and chosen in game.playable_actions
        if mine:
            actions[chosen.action_type.name] += 1
            if chosen.action_type == base.AT.END_TURN:
                ends.append(counts.hand(game, seat))
            if chosen.action_type == base.AT.DISCARD_RESOURCE:
                discards += 1
        game.execute(chosen)
        step += 1
    winner = game.winning_color()
    if verify:
        for record in game.state.action_records:
            action = record.action
            if action.action_type in (base.AT.ROLL, base.AT.BUY_DEVELOPMENT_CARD):
                action = action._replace(value=None)
            initial.execute(action, action_record=record)
        assert initial.state.player_state == game.state.player_state
        assert initial.state.board.buildings == game.state.board.buildings
        assert initial.state.board.roads == game.state.board.roads
        assert initial.winning_color() == winner
    trace = hashlib.sha256(repr([(r.action, r.result) for r in game.state.action_records]).encode()).hexdigest()
    return {"id": task["id"], "seed": seed, "count": n, "seat": seat, "opponent": opponent,
            "complete": winner is not None, "won": winner == game.state.colors[seat],
            "winner": None if winner is None else game.state.color_to_index[winner],
            "scores": [game.state.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in range(n)],
            "turns": game.state.num_turns, "decisions": step, "actions": dict(actions),
            "discard_cards": discards, "mean_end_hand": sum(ends) / len(ends) if ends else None,
            "verified": verify, "trace_sha256": trace, "seconds": round(time.monotonic() - started, 3)}


def _play(args):
    return play(*args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["batch"])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("run with PYTHONHASHSEED=0 (the Builder iterates string sets)")
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    done = {}
    partial = args.out.with_suffix(".partial.jsonl")
    if partial.exists():  # resume: keep finished rows of exactly these tasks
        ids = {t["id"] for t in tasks}
        for line in partial.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["id"] in ids:
                done[row["id"]] = row
    todo = [t for t in tasks if t["id"] not in done]
    with partial.open("a") as sink, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(_play, [(t, args.verify) for t in todo], chunksize=4):
            done[row["id"]] = row
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(done[t["id"]]) + "\n" for t in tasks))
    tmp.replace(args.out)
    partial.unlink()


if __name__ == "__main__":
    main()
