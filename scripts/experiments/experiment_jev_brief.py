#!/usr/bin/env python3
"""Matched JEV brief comparison: raw, raw_state+brief_options and brief arms.

positions: re-ask the archived lookahead positions (4 seats) plus fresh
           3-seat positions with a trade-funded city/settlement available.
games:     3-seat base games against two Builders on fresh layouts,
           seat-rotated, domestic trade off.

Paid use requires --key-file, --max-requests and --max-usd. --dry-run uses a
deterministic fake transport and never reads a key or opens a connection.
Every request and response is journaled per session. A receipt commits a
finished session; resume reuses receipts without rebilling and refuses an
interrupted paid session (journal without receipt) until it is inspected.

  PYTHONPATH=src python scripts/experiment_jev_brief.py positions --output DIR --max-requests 192 --max-usd 0.25 --dry-run
  PYTHONPATH=src python scripts/experiment_jev_brief.py games --output DIR --boards 8 --max-requests 9000 --max-usd 2 --dry-run
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from catan_engine.builder import BuildPolicy  # noqa: E402
from catan_engine.jev import MODEL, HttpTransport, JevError, JevPolicy  # noqa: E402
from catan_engine.jev_brief import (BriefJevPolicy, PublicPlays, brief_choices, brief_state,  # noqa: E402
                                    instruction)
from catan_engine.model import Terrain  # noqa: E402
from catan_engine.recording import SessionRecorder  # noqa: E402
from catan_engine.rust_backend import RustGame, RustSeafarersEnv  # noqa: E402
from catan_engine.seafarers import SeafarersGame  # noqa: E402

ARMS = ("raw", "raw_state+brief_options", "brief")
PRICE_PER_MILLION = 0.042          # USD per input token million, jev-1.13.0 (output free)
CALIBRATED_BYTES_PER_TOKEN = 1.7   # 96 journaled live calls, 2026-10-02
CAP_BYTES_PER_TOKEN = 1.0          # dollar-cap reservations deliberately overestimate tokens
SECONDS_PER_REQUEST = 0.4
GAME_RESERVE_BYTES = 40_000        # per request when reserving a whole game (raw p95 is ~31 KB)
PRIOR_CASES = ROOT / "work/jev-lookahead-20261002/tree/work/short-lookahead/prepared-v1/cases"
FRESH_POSITION_START, GAME_BOARD_START = 721_000_000, 722_000_000


# ---------------------------------------------------------------- layouts

def research_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:16])


def randomize_board(game: SeafarersGame, board_seed: int) -> None:
    """Research-only base layouts, the algorithm of placement_experiment.randomize_board
    (work/*/source snapshots): shuffled terrain and tokens, red tokens never adjacent.
    The shipped base scenario has fixed tiles, so seeds alone vary only dice/deck."""
    tiles = sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    terrains = [h.terrain for h in tiles]
    numbers = [h.number for h in tiles if h.number is not None]
    rng = random.Random(research_seed(board_seed, "terrain-and-numbers-v1"))
    rng.shuffle(terrains)
    productive = [h for h, terrain in zip(tiles, terrains) if terrain != Terrain.DESERT]
    for _ in range(10000):
        rng.shuffle(numbers)
        red = [h for h, number in zip(productive, numbers) if number in (6, 8)]
        if all(len(set(a.vertices) & set(b.vertices)) < 2 for i, a in enumerate(red) for b in red[i + 1:]):
            break
    else:
        raise ValueError("could not generate a non-touching red-token layout")
    remaining = iter(numbers)
    layout = deepcopy(game.layout)
    for tile, terrain in zip(tiles, terrains):
        number = None if terrain == Terrain.DESERT else next(remaining)
        game.board.hexes[tile.id] = replace(tile, terrain=terrain, number=number)
        layout["hexes"][tile.id].update(terrain=terrain.name.lower(), number=number)
        if terrain == Terrain.DESERT:
            game.board.robber_hex = tile.id
    game.layout = layout
    game.scenario = replace(game.scenario, layout=deepcopy(layout))


def board_fingerprint(game) -> str:
    tiles = [(h.id, h.terrain.name, h.number) for h in sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)]
    return hashlib.sha256(json.dumps(tiles).encode()).hexdigest()


class FreshBaseEnv(RustSeafarersEnv):
    """Native base env whose reset seed is also the research layout seed."""

    def __init__(self, players: int = 3, max_steps: int = 3000):
        super().__init__("base", players, max_steps, domestic_trade=False, fast=True)

    def reset(self, *, seed: int):
        initial = SeafarersGame("base", self.players, seed=seed, turn_rule=self.turn_rule,
                                domestic_trade=False, **self.options)
        for p in initial.players:
            p.is_bot = False
        randomize_board(initial, seed)
        self.layout_fingerprint = board_fingerprint(initial)
        self.game = RustGame(initial)
        self.seed, self.steps, self.failed = seed, 0, None
        self.history, self.trace = [], []
        return self.observe()


def registered_fingerprints() -> set[str]:
    seen = set()
    for path in list((ROOT / "work").glob("*/layouts.json")) + list((ROOT / "work").glob("*/*/layouts.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, list):
            seen.update(row["fingerprint"] for row in data if isinstance(row, dict) and "fingerprint" in row)
    return seen


def fresh_boards(start: int, count: int, exclude: set[str]) -> list[dict]:
    """Layouts not used by any registered experiment (fingerprint check)."""
    boards, seen = [], set(exclude)
    for board in range(start, start + count):
        game = SeafarersGame("base", 3, seed=board, domestic_trade=False)
        randomize_board(game, board)
        fingerprint = board_fingerprint(game)
        if fingerprint in seen:
            raise ValueError(f"layout {board} repeats a registered layout")
        seen.add(fingerprint)
        boards.append({"board": board, "fingerprint": fingerprint})
    return boards


# ---------------------------------------------------------------- transports and accounting

def body_bytes(body: dict) -> int:
    return len(json.dumps(body, allow_nan=False).encode())  # HttpTransport's serialization


def usd(tokens: float) -> float:
    return tokens * PRICE_PER_MILLION / 1_000_000


class FakeJev:
    """Deterministic offline stand-in reading only option effects.

    max_vp: maximum vp_change, then the first option (raw options: the first).
    max_vp_income: ties broken by own income change before the first option,
    which avoids the degenerate first-listed setup corner. Reports input
    tokens at the calibrated bytes/token ratio so accounting runs.
    """

    def __init__(self, mode: str = "max_vp_income"):
        if mode not in ("max_vp", "max_vp_income"):
            raise ValueError("unknown fake mode")
        self.mode, self.requests = mode, 0

    def __call__(self, body: dict) -> dict:
        self.requests += 1
        criteria = body["questions"]["action"]["criteria"]

        def key(name):
            value = criteria[name]
            effects = value.get("effects") if isinstance(value, dict) else None
            if not isinstance(effects, dict):
                return (0, 0)
            income = sum(effects.get("income_change_per_roll", {}).values()) if self.mode == "max_vp_income" else 0
            return (effects.get("vp_change", 0), income)
        best = max(key(k) for k in criteria)
        choice = next(k for k in criteria if key(k) == best)
        return {"model": "fake-offline", "answers": {"action": {
            "type": "choice", "choice": choice, "confidence": 1.0,
            "probabilities": {k: float(k == choice) for k in criteria}}},
            "usage": {"input_tokens": round(body_bytes(body) / CALIBRATED_BYTES_PER_TOKEN), "output_tokens": 0}}


class BudgetedTransport:
    """Refuses any request that could pass the request or dollar cap.

    Each request reserves a deliberately high estimate (1 byte per token);
    provider usage replaces the reservation when reported. Prior spending
    and requests are loaded from journals, including unfinished sessions.
    """

    def __init__(self, inner, *, max_requests: int, max_usd: float, used_requests: int = 0, spent_usd: float = 0.0):
        self.inner, self.max_requests, self.max_usd = inner, max_requests, max_usd
        self.used_requests, self.spent_usd = used_requests, spent_usd

    def __call__(self, body: dict) -> dict:
        reserve = usd(body_bytes(body) / CAP_BYTES_PER_TOKEN)
        if self.used_requests >= self.max_requests:
            raise JevError("experiment request cap reached; no request sent")
        if self.spent_usd + reserve > self.max_usd:
            raise JevError("experiment dollar cap would be exceeded; no request sent")
        self.used_requests += 1
        self.spent_usd += reserve
        response = self.inner(body)
        tokens = response.get("usage", {}).get("input_tokens") if isinstance(response, dict) else None
        if type(tokens) is int and tokens >= 0:
            self.spent_usd += usd(tokens) - reserve
        return response


def journal_spending(sessions: Path) -> tuple[int, float]:
    """Requests and conservative dollars already recorded in every journal."""
    requests, spent = 0, 0.0
    for directory in sorted(p for p in sessions.glob("*") if p.is_dir()):
        names = [directory / "events.jsonl", directory / "events.jsonl.gz"]
        for path in names:
            if not path.exists():
                continue
            opener = gzip.open if path.suffix == ".gz" else open
            pending = None
            with opener(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue  # an unterminated final line after a crash
                    if event.get("event") == "jev_request":
                        requests += 1
                        if pending is not None:
                            spent += pending
                        pending = usd(body_bytes(event["body"]) / CAP_BYTES_PER_TOKEN)
                    elif event.get("event") == "jev_response" and pending is not None:
                        tokens = event.get("response", {}).get("usage", {}).get("input_tokens")
                        spent += usd(tokens) if type(tokens) is int and tokens >= 0 else pending
                        pending = None
            if pending is not None:
                spent += pending
    return requests, spent


# ---------------------------------------------------------------- run store

def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=1, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class RunStore:
    """One writer; resume only with an identical configuration; verified receipts."""

    def __init__(self, output: Path, config: dict, *, resume: bool):
        self.output, self.config, self.resume = output, config, resume

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=self.resume)
        self.lock = (self.output / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise SystemExit("run is already being written by another process")
        identity = self.output / "run.json"
        if identity.exists():
            if json.loads(identity.read_text()) != self.config:
                self.lock.close()
                raise SystemExit("resume configuration differs (settings, sources or inputs); use a new --output")
        elif any(p.name != ".lock" for p in self.output.iterdir()):
            self.lock.close()
            raise SystemExit("output has files but no run.json; choose a new --output")
        else:
            atomic_json(identity, self.config)
        return self

    def __exit__(self, *exc):
        self.lock.close()

    def receipts(self) -> dict[str, dict]:
        done = {}
        for path in sorted((self.output / "receipts").glob("*.json")):
            record = json.loads(path.read_text())
            for name, digest in record["artifacts"].items():
                artifact = self.output / name
                if not artifact.is_file() or file_hash(artifact) != digest:
                    raise SystemExit(f"committed artifact missing or corrupt: {artifact}")
            done[path.stem] = record
        return done

    def commit(self, key: str, row: dict, session: Path) -> None:
        artifacts = {str(p.relative_to(self.output)): file_hash(p) for p in sorted(session.iterdir()) if p.is_file()}
        atomic_json(self.output / "receipts" / f"{key}.json", {**row, "artifacts": artifacts})


def source_hashes() -> dict[str, str]:
    files = [ROOT / "scripts/experiments/experiment_jev_brief.py"] + [
        ROOT / "src/catan_engine" / name for name in (
            "jev_brief.py", "jev.py", "builder.py", "builder_features.py", "rust_backend.py", "recording.py")]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in files}


def guard_session(session: Path) -> None:
    if session.exists():
        raise SystemExit(f"interrupted attempt {session.name} has a journal but no receipt: inspect it; "
                         "it may have been billed. Re-running requires a new --output.")


# ---------------------------------------------------------------- shared game driver

def builder_seed(board: int, seat: int) -> int:
    return research_seed(board, seat, "jev-brief-builder-v1") % (2 ** 31)


def run_builder_game(board: int, visit=None, *, max_steps: int = 3000) -> dict:
    """Three Builders on a fresh layout.

    visit(obs, seat, known, recent, action, continuing, plan) sees each
    decision after Builder chose `action`; `continuing` marks a committed plan
    step and `plan` lists the further steps Builder just committed to. A true
    return value stops the game.
    """
    env = FreshBaseEnv(3, max_steps)
    env.reset(seed=board)
    policies = [BuildPolicy(builder_seed(board, s)) for s in range(3)]
    memories, recent = [PublicPlays() for _ in range(3)], [[] for _ in range(3)]
    while env.actor is not None:
        seat, policy = env.actor, policies[env.actor]
        obs = env.observe()
        known = memories[seat].update(obs)
        continuing = (bool(policy.plan) and policy.plan_turn == obs["view"]["turn"]
                      and policy.plan[0] in obs["action_templates"])
        action = policy.choose_action(deepcopy(obs))
        plan = deepcopy(policy.plan) if not continuing and policy.plan_turn == obs["view"]["turn"] else []
        if visit and visit(obs, seat, known, recent[seat], action, continuing, plan):
            break
        recent[seat] = (recent[seat] + [{"turn": obs["view"]["turn"], "action": deepcopy(action)}])[-12:]
        env.step(seat, action)
    return {"board": board, "fingerprint": env.layout_fingerprint, "winner": env.game.winner,
            "steps": env.steps, "terminated": env.terminated, "truncated": env.truncated}


def path_options(steps_list: list[list[dict]]) -> list[int]:
    """Options that build a city/settlement now or start a funded trade sequence to one."""
    macro_firsts = [s[0] for s in steps_list if len(s) > 1 and s[-1]["type"] in ("build_city", "build_settlement")]
    return [i for i, steps in enumerate(steps_list)
            if steps[-1]["type"] in ("build_city", "build_settlement") or (len(steps) == 1 and steps[0] in macro_firsts)]


# ---------------------------------------------------------------- positions mode

def raw_request(observation: dict, recent: list) -> dict:
    """The current JevPolicy top-level request, captured without sending it."""
    captured = []

    def capture(body):
        captured.append(deepcopy(body))
        criteria = body["questions"]["action"]["criteria"]
        key = next(iter(criteria))
        return {"answers": {"action": {"type": "choice", "choice": key, "confidence": 1.0,
                                       "probabilities": {k: float(k == key) for k in criteria}}}}
    policy = JevPolicy(capture)
    policy.recent_actions = deepcopy(recent)
    policy.choose_action(observation)
    return captured[0]


def select_fresh_positions(count: int, exclude: set[str]) -> tuple[list[dict], list[dict]]:
    """First own action phase after turn 24 with a trade-funded city/settlement, per board and seat."""
    cases, boards = [], []
    board = FRESH_POSITION_START
    while len(cases) < count:
        layout = fresh_boards(board, 1, exclude)[0]
        exclude.add(layout["fingerprint"])
        boards.append({**layout, "split": "positions"})
        for focal in range(3):
            if len(cases) >= count:
                break
            found = []

            def visit(obs, seat, known, recent, action, continuing, plan):
                view = obs["view"]
                if seat != focal or view["phase"] != "action" or view["turn"] <= 24:
                    return False
                choices = brief_choices(obs, known)
                if any(len(c.steps) > 1 and c.steps[-1]["type"] in ("build_city", "build_settlement") for c in choices):
                    found.append({"id": f"fresh-board-{board}-seat-{focal}-step-{obs['step']}", "split": "fresh3",
                                  "board": board, "fingerprint": layout["fingerprint"], "seat": focal,
                                  "observation": deepcopy(obs), "known_development_plays": dict(known),
                                  "recent_own_actions": deepcopy(recent)})
                    return True
                return False
            run_builder_game(board, visit)
            cases += found
        board += 1
    return cases, boards


def load_cases(output: Path, fresh: int, use_prior: bool) -> list[dict]:
    """Deterministic preparation before any request; reused only via a complete manifest."""
    directory, manifest = output / "cases", output / "cases.json"
    if manifest.exists():
        listed = json.loads(manifest.read_text())["cases"]
        for name, digest in listed.items():
            path = directory / f"{name}.json"
            if not path.is_file() or file_hash(path) != digest:
                raise SystemExit(f"prepared case missing or changed: {path}")
        return [json.loads((directory / f"{name}.json").read_text()) for name in listed]
    if (output / "sessions").exists():
        raise SystemExit("sessions exist without a complete case manifest; use a new --output")
    cases = []
    if use_prior:
        for path in sorted(PRIOR_CASES.glob("*.json")):
            case = json.loads(path.read_text())
            obs = case["observation"]
            cases.append({"id": case["id"], "split": case["split"], "observation": obs,
                          "known_development_plays": obs.get("known_development_plays", {}),
                          "raw_request": case["request"], "source": str(path.relative_to(ROOT)),
                          "source_sha256": file_hash(path)})
    fresh_cases, boards = select_fresh_positions(fresh, registered_fingerprints())
    for case in fresh_cases:
        case["raw_request"] = raw_request(case["observation"], case.pop("recent_own_actions"))
    cases += fresh_cases
    if len(cases) != fresh + (len(list(PRIOR_CASES.glob("*.json"))) if use_prior else 0):
        raise SystemExit("case preparation produced an unexpected number of cases")
    for case in cases:
        atomic_json(directory / f"{case['id']}.json", case)
    atomic_json(output / "layouts.json", boards)
    atomic_json(manifest, {"cases": {c["id"]: file_hash(directory / f"{c['id']}.json") for c in cases}})
    return cases


def arm_request(case: dict, arm: str) -> tuple[dict, list[dict], str, list[list[dict]]]:
    """(state, options, instruction, steps per option) for one arm at one position."""
    raw = case["raw_request"]
    question = raw["questions"]["action"]
    obs, known = case["observation"], Counter(case["known_development_plays"])
    players = len(obs["view"]["players"])
    if arm == "raw":
        options = list(question["criteria"].values())
        if [o["action"] for o in options] != obs["action_templates"]:
            raise ValueError("raw request options differ from the observation's templates")
        return raw["state"], options, question["instructions"], [[t] for t in obs["action_templates"]]
    choices = brief_choices(obs, known)
    options, steps = [c.entry for c in choices], [c.steps for c in choices]
    if arm == "raw_state+brief_options":
        state = json.loads(raw["state"]) if isinstance(raw["state"], str) else raw["state"]
        return state, options, instruction(players, state_mode="raw"), steps
    return brief_state(obs, known), options, instruction(players), steps


def positions_paths(case: dict, arm: str, steps: list[list[dict]]) -> list[int]:
    if arm != "raw":
        return path_options(steps)
    # Raw options have no macros; a trade counts when it starts a funded sequence.
    obs, known = case["observation"], Counter(case["known_development_plays"])
    macros = [c.steps for c in brief_choices(obs, known) if len(c.steps) > 1]
    return [i for i in path_options(steps + macros) if i < len(steps)]


def run_positions(args, store: RunStore, transport) -> list[dict]:
    cases = load_cases(args.output, args.fresh, not args.no_prior)
    jobs = [(case["id"], arm, repeat) for case in cases for arm in ARMS for repeat in range(args.repeats)]
    random.Random(args.seed).shuffle(jobs)
    by_id = {case["id"]: case for case in cases}
    done = store.receipts()
    pending = [j for j in jobs if f"{j[0]}-{j[1]}-{j[2]}" not in done]
    projected = sum(usd(body_bytes(_body(by_id[c], a)) / CAP_BYTES_PER_TOKEN) for c, a, _ in pending)
    print(f"{len(jobs)} planned requests, {len(pending)} pending; conservative pending cost ${projected:.4f}", flush=True)
    if len(pending) > transport.max_requests - transport.used_requests:
        raise SystemExit("planned requests exceed --max-requests")
    if transport.spent_usd + projected > transport.max_usd:
        raise SystemExit("conservative projected cost exceeds --max-usd")
    rows = [done[k] for k in sorted(done)]
    for case_id, arm, repeat in pending:
        key = f"{case_id}-{arm}-{repeat}"
        session = args.output / "sessions" / key
        guard_session(session)
        case = by_id[case_id]
        state, options, text, steps = arm_request(case, arm)
        recorder = SessionRecorder(session)
        recorder.context = {"case": case_id, "arm": arm, "repeat": repeat}
        policy = JevPolicy(transport, model=MODEL, max_requests=1, event_sink=recorder.record)
        try:
            index = policy._choose(state, options, text)
        finally:
            recorder.finalize()
        decision = policy.decisions[-1]
        paths = positions_paths(case, arm, steps)
        end = next(i for i, s in enumerate(steps) if s[0]["type"] == "end_turn")
        row = {"id": case_id, "split": case["split"], "arm": arm, "repeat": repeat, "index": index,
               "chosen": options[index].get("label", options[index].get("action")),
               "macro_chosen": len(steps[index]) > 1,
               "city_settlement_path_chosen": index in paths,
               "city_settlement_path_probability": sum(decision["probabilities"][f"option_{i}"] for i in paths),
               "end_turn_probability": decision["probabilities"][f"option_{end}"],
               "options": len(options), "request_bytes": body_bytes(_body_from(state, options, text)),
               "confidence": decision["confidence"], "usage": recorder.usage_summary()}
        recorder.write_json("result.json", row)
        store.commit(key, row, session)
        rows.append(row)
        print(f"{key}: option {index} path={row['city_settlement_path_chosen']}", flush=True)
    return rows


def _body_from(state, options, text) -> dict:
    criteria = {f"option_{i}": o if isinstance(o, (str, dict, list)) else {"value": o} for i, o in enumerate(options)}
    return {"model": MODEL, "state": state,
            "questions": {"action": {"type": "choice", "instructions": text, "criteria": criteria}}}


def _body(case: dict, arm: str) -> dict:
    state, options, text, _ = arm_request(case, arm)
    return _body_from(state, options, text)


def summarize_positions(rows: list[dict]) -> dict:
    out = {}
    for arm in ARMS:
        for split in sorted({r["split"] for r in rows}):
            subset = [r for r in rows if r["arm"] == arm and r["split"] == split]
            if subset:
                out[f"{arm}/{split}"] = {
                    "calls": len(subset), "path_chosen": sum(r["city_settlement_path_chosen"] for r in subset),
                    "mean_path_probability": round(sum(r["city_settlement_path_probability"] for r in subset) / len(subset), 4),
                    "macro_chosen": sum(r["macro_chosen"] for r in subset),
                    "input_tokens": sum(r["usage"]["input_tokens"] for r in subset)}
    return out


# ---------------------------------------------------------------- games mode

def make_policy(arm: str, transport, *, max_requests: int, sink):
    if arm == "raw":
        return JevPolicy(transport, max_requests=max_requests, event_sink=sink)
    return BriefJevPolicy(transport, state_mode="raw" if arm == "raw_state+brief_options" else "brief",
                          max_requests=max_requests, event_sink=sink)


def play_jev_game(board: int, seat: int, arm: str, transport, *, max_requests: int, sink=None,
                  max_steps: int = 3000) -> dict:
    """One seat-rotated game: the arm's policy at `seat`, Builders elsewhere."""
    env = FreshBaseEnv(3, max_steps)
    env.reset(seed=board)
    sent = []

    def counted(body):
        sent.append(body_bytes(body))
        return transport(body)
    jev = make_policy(arm, counted, max_requests=max_requests, sink=sink)
    policies = {s: BuildPolicy(builder_seed(board, s)) for s in range(3) if s != seat}
    policies[seat] = jev
    discarded, error, started = 0, None, time.perf_counter()
    try:
        while env.actor is not None:
            actor = env.actor
            action = policies[actor].choose_action(env.observe())
            if actor == seat and action["type"] == "discard":
                discarded += sum(action["resources"].values())
            env.step(actor, action)
    except JevError as exc:
        error = f"{type(exc).__name__}: {exc}"
        capped = "request budget exhausted" in str(exc)
    except Exception as exc:  # preserved, never converted to a loss
        error, capped = f"{type(exc).__name__}: {exc}", False
    else:
        capped = False
    view = env.observe(seat)["view"]
    macros = getattr(jev, "macros", [])
    return {"board": board, "seat": seat, "arm": arm, "fingerprint": env.layout_fingerprint,
            "outcome": ("request_cap" if capped else "error" if error else
                        "completed" if env.terminated else "truncated"), "error": error,
            "winner": env.game.winner, "won": env.game.winner == seat, "steps": env.steps,
            "final_scores": [p["score"] for p in view["players"]], "requests": jev.request_count,
            "request_bytes": sum(sent),
            "local_macro_steps": getattr(jev, "local_steps", 0), "cards_discarded": discarded,
            "macros": {s: sum(m["status"] == s for m in macros) for s in ("completed", "aborted", "in_progress")},
            "provider_failures": len(jev.failures), "seconds": round(time.perf_counter() - started, 2)}


def run_games(args, store: RunStore, transport) -> list[dict]:
    layouts = args.output / "layouts.json"
    boards = (json.loads(layouts.read_text()) if layouts.exists()
              else fresh_boards(GAME_BOARD_START, args.boards, registered_fingerprints()))
    atomic_json(layouts, [{**b, "split": "games"} for b in boards])
    jobs = [(b["board"], seat, arm) for b in boards for seat in range(3) for arm in ARMS]
    random.Random(args.seed).shuffle(jobs)
    done = store.receipts()
    rows = [done[k] for k in sorted(done)]
    for board, seat, arm in jobs:
        key = f"{board}-{seat}-{arm}"
        if key in done:
            continue
        session = args.output / "sessions" / key
        guard_session(session)
        # Start a game only if its own cap fits the global caps, so a paid game
        # is never cut off by the experiment budget part way through.
        reserve = usd(args.max_requests_per_game * GAME_RESERVE_BYTES / CAP_BYTES_PER_TOKEN)
        if (transport.used_requests + args.max_requests_per_game > transport.max_requests
                or transport.spent_usd + reserve > transport.max_usd):
            raise SystemExit(f"stopping before {key}: remaining budget cannot cover --max-requests-per-game "
                             f"({args.max_requests_per_game} requests, ${reserve:.3f} reserved)")
        recorder = SessionRecorder(session)
        recorder.context = {"board": board, "seat": seat, "arm": arm}
        try:
            row = play_jev_game(board, seat, arm, transport, max_requests=args.max_requests_per_game,
                                sink=recorder.record)
        finally:
            recorder.finalize()
        row["usage"] = recorder.usage_summary()
        recorder.write_json("result.json", row)
        if row["outcome"] == "error" and "experiment" in (row["error"] or ""):
            raise SystemExit(f"{key}: {row['error']}; the session journal is kept and blocks a silent rerun")
        store.commit(key, row, session)
        rows.append(row)
        print(f"{key}: {row['outcome']} winner={row['winner']} requests={row['requests']}", flush=True)
    return rows


def summarize_games(rows: list[dict]) -> dict:
    out = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        if subset:
            out[arm] = {"games": len(subset), "wins": sum(r["won"] for r in subset),
                        "completed": sum(r["outcome"] == "completed" for r in subset),
                        "request_capped": sum(r["outcome"] == "request_cap" for r in subset),
                        "errors": sum(r["outcome"] == "error" for r in subset),
                        "requests": sum(r["requests"] for r in subset),
                        "requests_per_game": round(sum(r["requests"] for r in subset) / len(subset), 1),
                        "request_bytes": sum(r["request_bytes"] for r in subset),
                        "cards_discarded": sum(r["cards_discarded"] for r in subset),
                        "macros": {k: sum(r["macros"][k] for r in subset) for k in ("completed", "aborted", "in_progress")},
                        "input_tokens": sum(r["usage"]["input_tokens"] for r in subset)}
    return out


def projection(rows: list[dict], *, scale: float = 1.0) -> dict:
    """Tokens at the calibrated 1.7 bytes/token, $ at the list price, 0.4 s per request."""
    out = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        if not subset:
            continue
        requests = sum(r.get("requests", 1) for r in subset) * scale
        tokens = sum(r["request_bytes"] for r in subset) * scale / CALIBRATED_BYTES_PER_TOKEN
        out[arm] = {"requests": round(requests), "input_tokens": round(tokens), "usd": round(usd(tokens), 4),
                    "wall_seconds_requests": round(requests * SECONDS_PER_REQUEST)}
    total = {k: sum(v[k] for v in out.values()) for k in ("requests", "input_tokens", "usd", "wall_seconds_requests")}
    return {**out, "total": {**total, "usd": round(total["usd"], 4)}}


# ---------------------------------------------------------------- entry point

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("positions", "games"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-requests", type=int, required=True, help="total cap, including earlier sessions")
    parser.add_argument("--max-usd", type=float, help="total dollar cap (required unless --dry-run)")
    parser.add_argument("--key-file", type=Path, help="TypeSafe API key file (required unless --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="deterministic fake transport; no key, no network")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--fresh", type=int, default=16, help="fresh 3-seat positions added to the prior cases")
    parser.add_argument("--no-prior", action="store_true")
    parser.add_argument("--boards", type=int, default=8)
    parser.add_argument("--max-requests-per-game", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261005)
    args = parser.parse_args(argv)
    if args.max_requests < 1 or args.repeats < 1 or args.boards < 1 or args.fresh < 0:
        parser.error("positive budgets required")
    if not args.dry_run:
        if args.key_file is None:
            parser.error("--key-file is required for a paid run (or use --dry-run)")
        if args.max_usd is None:
            parser.error("--max-usd is required for a paid run")
    if args.max_usd is not None and not (math.isfinite(args.max_usd) and args.max_usd > 0):
        parser.error("--max-usd must be a positive finite number")
    if args.max_requests_per_game < 1:
        parser.error("--max-requests-per-game must be positive")
    max_usd = args.max_usd if args.max_usd is not None else float("inf")
    config = {"kind": "jev-brief-v1", "mode": args.mode, "dry_run": args.dry_run, "arms": list(ARMS),
              "repeats": args.repeats, "fresh": args.fresh, "prior": not args.no_prior, "boards": args.boards,
              "seed": args.seed, "max_requests_per_game": args.max_requests_per_game, "sources": source_hashes(),
              "prior_inputs": {p.name: file_hash(p) for p in sorted(PRIOR_CASES.glob("*.json"))}
              if args.mode == "positions" and not args.no_prior else {}}
    with RunStore(args.output, config, resume=args.resume) as store:
        used, spent = journal_spending(args.output / "sessions")
        print(f"journals so far: {used} requests, conservative ${spent:.4f}", flush=True)

        def live(body):  # key is read only when a paid request is actually due
            if live.http is None:
                live.http = HttpTransport(args.key_file.read_text().strip(),
                                          max_requests=max(1, args.max_requests - used))
            return live.http(body)
        live.http = None
        transport = BudgetedTransport(FakeJev() if args.dry_run else live, max_requests=args.max_requests,
                                      max_usd=max_usd, used_requests=used, spent_usd=spent)
        rows = (run_positions if args.mode == "positions" else run_games)(args, store, transport)
        summary = summarize_positions(rows) if args.mode == "positions" else summarize_games(rows)
        summary = {"summary": summary, "projection_at_calibration": projection(rows),
                   "requests": transport.used_requests,
                   "conservative_usd": round(transport.spent_usd, 6), "dry_run": args.dry_run}
        atomic_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
