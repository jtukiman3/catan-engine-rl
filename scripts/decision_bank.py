"""Build and summarise the base-game decision bank (state-compression milestone 2).

Definitions, determinization and pairing are documented in ``catan_engine.decision_bank``.

    python scripts/decision_bank.py build --out DIR --positions 100 --continuations 64 --workers 2
    python scripts/decision_bank.py summary --bank DIR

``--board-seed-base`` / ``--game-seed-base`` (defaults 900000 / 1900000, the eval bank's) move
the boards and dice of game i to base + i, for a training bank on disjoint boards; they are
recorded in ``bank.json`` definitions and a resume with other bases stops.

``build`` is resumable: self-play games are appended to ``DIR/games.jsonl``, each finished
position is ``DIR/positions/<id>.npz``, and a rerun only does what is missing (with the
same ``--continuations`` / ``--draws``; a mismatch stops). Workers are spawned with
PYTHONHASHSEED=0 (Builder iterates string sets), so a bank reproduces bit for bit.
``DIR/bank.json`` holds the rules, definitions, coverage and timing.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catan_engine import decision_bank as db  # noqa: E402
from catan_engine import experiments as ex  # noqa: E402


def _read_games(path: Path) -> dict[int, dict]:
    games = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                game = json.loads(line)
                games[game["game_index"]] = game
    return games


def _select(games: dict[int, dict], wanted: int) -> tuple[list[dict], list[int]] | None:
    """The first ``wanted`` positions in (game, step) order, and the games they span; None if too few."""
    positions, used = [], []
    for index in range(len(games)):
        if index not in games:
            return None
        used.append(index)
        positions.extend(games[index]["positions"])
        if len(positions) >= wanted:
            return positions[:wanted], used
    return None


def _coverage(games: list[dict]) -> dict:
    encountered = sum(g["own_main_decisions"] for g in games)
    qualifying = sum(g["qualifying"] for g in games)
    types: dict[str, int] = {}
    for g in games:
        for kind, n in g["qualifying_builder_types"].items():
            types[kind] = types.get(kind, 0) + n
    return {"games": len(games), "own_main_decisions": encountered, "qualifying": qualifying,
            "fraction": round(qualifying / encountered, 4) if encountered else None,
            "games_with_no_point": sum(g["qualifying"] == 0 for g in games),
            "builder_pick_types_at_qualifying": dict(sorted(types.items())),
            "outcomes": {o: sum(g["outcome"] == o for g in games) for o in ("completed", "truncated")}}


def build(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "bank.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if (old["continuations"], old["draws"]) != (args.continuations, args.draws):
            sys.exit(f"{out} was built with continuations={old['continuations']} draws={old['draws']}")
        bases = (old["definitions"]["board_seed_base"], old["definitions"]["game_seed_base"])
        if bases != (args.board_seed_base, args.game_seed_base):
            sys.exit(f"{out} was built with board/game seed bases {bases}")
    games_path = out / "games.jsonl"
    games = _read_games(games_path)
    for game in games.values():
        expected = (db.board_seed(game["game_index"], args.board_seed_base),
                    db.game_seed(game["game_index"], args.game_seed_base))
        if (game["board_seed"], game["seed"]) != expected:
            sys.exit(f"{games_path}: game {game['game_index']} has board/game seeds "
                     f"{(game['board_seed'], game['seed'])}, not {expected} from the given seed bases")
    started = time.perf_counter()
    while (selected := _select(games, args.positions)) is None:
        # Lowest missing game indices first: an interrupted parallel run can leave gaps.
        have = sum(len(g["positions"]) for g in games.values())
        size = max(args.workers, math.ceil(max(0, args.positions - have) / 1.8))
        batch, index = [], 0
        while len(batch) < size:
            if index not in games:
                batch.append(index)
            index += 1

        def done(game: dict) -> None:
            games[game["game_index"]] = game
            with games_path.open("a") as handle:
                handle.write(json.dumps(game) + "\n")

        ex._parallel(db.play_game, batch, args.workers, args.board_seed_base, args.game_seed_base, done=done)
    positions, used = selected
    games_seconds = time.perf_counter() - started
    print(f"{len(positions)} positions from games 0..{used[-1]} ({games_seconds:.0f}s of self-play)", flush=True)
    tasks = []
    for entry in positions:
        path = out / "positions" / f"{entry['position_id']}.npz"
        if path.exists():
            meta = db.load_position(path)["meta"]
            if (meta["continuations"], meta["draws"], meta["bank_version"]) != (
                    args.continuations, args.draws, db.BANK_VERSION):
                sys.exit(f"{path} was built with continuations={meta['continuations']} draws={meta['draws']} "
                         f"bank_version={meta['bank_version']}; use another --out")
        else:
            tasks.append((entry, games[entry["game_index"]]["replay"], args.continuations, args.draws, str(path)))
    finished = [0]

    def saved(meta: dict) -> None:
        finished[0] += 1
        print(f"[{finished[0]}/{len(tasks)}] {meta['position_id']}: {len(meta['candidates'])} candidates, "
              f"{meta['seconds']['per_continuation']}s/continuation", flush=True)

    started = time.perf_counter()
    ex._parallel(db.position_task, tasks, args.workers, done=saved)
    wall = time.perf_counter() - started
    metas = [db.load_position(out / "positions" / f"{e['position_id']}.npz")["meta"] for e in positions]
    continuation_seconds = sum(m["seconds"]["continuations"] for m in metas)
    continuations = sum(len(m["candidates"]) * m["continuations"] for m in metas)
    manifest = {
        "bank_version": db.BANK_VERSION, "rules": db.RULES, "lineup": ["builder"] * 3,
        "definitions": {"candidate_types": db.CANDIDATE_TYPES, "min_candidates": db.MIN_CANDIDATES,
                        "road_cap": db.ROAD_CAP, "positions_per_game": db.POSITIONS_PER_GAME,
                        "board_seed_base": args.board_seed_base, "game_seed_base": args.game_seed_base},
        "continuations": args.continuations, "draws": args.draws, "positions": [m["position_id"] for m in metas],
        "coverage": _coverage([games[i] for i in used]),
        "candidates": {"mean": round(float(np.mean([len(m["candidates"]) for m in metas])), 3),
                       "builder_extra": sum(m["builder_extra"] for m in metas),
                       "roads_capped": sum(m["roads"]["roads_legal"] > m["roads"]["roads_kept"] for m in metas)},
        "timing": {"continuations": continuations, "cpu_seconds": round(continuation_seconds, 1),
                   "seconds_per_continuation": round(continuation_seconds / max(1, continuations), 4),
                   "wall_seconds_this_run": round(wall, 1), "workers": args.workers},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("coverage", "candidates", "timing")}, indent=2))
    return 0


def summary(args: argparse.Namespace) -> int:
    bank = db.load_bank(args.bank)
    if not bank:
        sys.exit(f"no positions in {args.bank}")
    rng = np.random.default_rng(0)
    first = lambda kind: [next((i for i, (a, c) in enumerate(zip(p["meta"]["candidates"], p["meta"]["choice"]))
                                if c and a["type"] == kind), p["meta"]["builder_index"]) for p in bank]
    picks = {"builder": [p["meta"]["builder_index"] for p in bank],
             "end_turn": first("end_turn"),
             "random": [int(rng.choice(np.flatnonzero(p["meta"]["choice"]))) for p in bank],
             "oracle (descriptive, biased up)": [int(np.argmax(np.where(p["meta"]["choice"], db.candidate_values(p),
                                                                        -np.inf))) for p in bank]}
    print(json.dumps(db.evaluate_picks(bank, picks), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="generate positions and their paired value table")
    b.add_argument("--out", required=True)
    b.add_argument("--positions", type=int, default=100)
    b.add_argument("--continuations", type=int, default=64)
    b.add_argument("--draws", type=int, default=db.DRAWS, help="afterstates per development purchase")
    b.add_argument("--workers", type=int, default=2)
    b.add_argument("--board-seed-base", type=int, default=db.BOARD_SEED_BASE,
                   help="board seed of game 0 (default: the eval bank's; use another for a disjoint training bank)")
    b.add_argument("--game-seed-base", type=int, default=db.GAME_SEED_BASE, help="game (dice) seed of game 0")
    s = commands.add_parser("summary", help="reference pickers through evaluate_picks")
    s.add_argument("--bank", required=True)
    args = parser.parse_args(argv)
    return build(args) if args.command == "build" else summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
