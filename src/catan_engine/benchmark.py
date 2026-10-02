"""Offline, seat-rotated Seafarers policy evaluation with exact replay artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

from .model import Commodity, Resource
from .rl import Policy, RandomPolicy, SeafarersEnv
from .recording import SessionRecorder


def source_fingerprints(*, backend: str = "python") -> dict[str, str]:
    """Identify the actual rules/policies even in an uncommitted worktree."""
    names = ("engine.py", "model.py", "seafarers.py", "seafarers_maps.py", "seafarers_extended_maps.py",
             "rl.py", "jev.py", "benchmark.py", "recording.py", "visibility.py", "dataset.py")
    fingerprints = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}
    if backend == "rust":
        root = Path(__file__).resolve().parents[2]
        for path in [root / "src/catan_engine/rust_backend.py", root / "scripts/build_native.py",
                     *sorted((root / "native/src").glob("*.rs")), root / "native/Cargo.toml", root / "native/Cargo.lock"]:
            fingerprints[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif backend != "python":
        raise ValueError("backend must be python or rust")
    return fingerprints


def _environment_class(backend):
    if backend == "rust":
        from .rust_backend import RustSeafarersEnv
        return RustSeafarersEnv
    if backend != "python":
        raise ValueError("backend must be python or rust")
    return SeafarersEnv


class InvariantError(AssertionError):
    """Known local diagnostic, safe to preserve in the research journal."""


def check_invariants(env: SeafarersEnv) -> None:
    game = env.game
    if hasattr(game, "native"):
        state = json.loads(game.native.state())
        supply = json.loads(state["initial_view"])["supply"]
        for names,bank,key,expected in ((Resource,state["bank"],"resources",supply["resources"]),
                                      (Commodity,state["ck"]["bank"],"commodities",supply["commodities"])):
            for index,material in enumerate(names):
                counts = [bank[index], *(p[key][index] for p in state["players"])]
                if min(counts)<0 or sum(counts)!=expected:
                    raise InvariantError(f"material conservation failed: {material.name}")
    else:
        for resource in Resource:
            counts = [game.bank[resource], *(p.resources[resource] for p in game.players)]
            if min(counts) < 0 or sum(counts) != game.resource_supply:
                raise InvariantError(f"resource conservation failed: {resource.name}")
        for commodity in Commodity:
            counts = [game.commodity_bank[commodity], *(p.commodities[commodity] for p in game.players)]
            if min(counts) < 0 or sum(counts) != game.commodity_supply:
                raise InvariantError(f"commodity conservation failed: {commodity.name}")
    if not env.terminated and not game.acting_players:
        raise InvariantError("unfinished game has no actor")
    if env.terminated and (game.phase != "game_over" or game.acting_players):
        raise InvariantError("inconsistent terminal state")


def run_episode(scenario: str, players: int, seed: int, max_steps: int,
                factories: list[Callable[[int], Policy]], *,
                session_dir: Path | str | None = None, cities_knights: bool = False,
                turn_rule: str = "paired", backend: str = "python") -> tuple[dict, dict]:
    """Run and journal an episode; default destination is work/policy-sessions/ID."""
    if len(factories) != players:
        raise ValueError("one policy factory per seat is required")
    env = _environment_class(backend)(scenario, players, max_steps, cities_knights=cities_knights, turn_rule=turn_rule)
    observation = env.reset(seed=seed)
    policies = [factory(seed * 1009 + seat) for seat, factory in enumerate(factories)]
    provenance = source_fingerprints(backend=backend)
    recorder = SessionRecorder(session_dir)
    policy_configs = []
    for seat, policy in enumerate(policies):
        config = {"seat": seat, "class": f"{type(policy).__module__}.{type(policy).__qualname__}",
                  "factory_seed": seed * 1009 + seat}
        config.update({key: getattr(policy, key) for key in
                       ("model", "state_format", "max_requests", "favor_building") if hasattr(policy, key)})
        if hasattr(policy, "transport"):
            transport = policy.transport
            transport_type = transport if hasattr(transport, "__qualname__") else type(transport)
            config["transport"] = f"{transport_type.__module__}.{transport_type.__qualname__}"
        policy_configs.append(config)
        if hasattr(policy, "event_sink"):
            previous_sink = policy.event_sink

            def capture(event, previous=previous_sink):
                recorder.record(event)
                if previous is not None:
                    previous(event)

            policy.event_sink = capture
    manifest = {"schema_version": 2, "session_id": recorder.session_id,
                "scenario": scenario, "players": players, "seed": seed, "max_steps": max_steps,
                "cities_knights": cities_knights, "turn_rule": turn_rule,
                "policies": policy_configs, "source_fingerprints": provenance,
                "observation_schema_version": observation["schema_version"],
                "visibility_version": 1,
                "visibility": "Omniscient research archive plus separately filtered player observations.",
                "rl_semantics": "One engine action per step; next observation belongs to the same acting seat. "
                                "Other seats may act before this seat acts again. Rewards are a per-seat vector.",
                "jev_probability_semantics": "Provider option probabilities are metadata, not behavior-policy "
                                             "sampling probabilities or calibrated win probabilities."}
    if backend == "rust":
        from .rust_backend import ENGINE
        manifest["engine"] = ENGINE
    recorder.write_json("manifest.json", manifest)
    recorder.record({"event": "session_started", **manifest, "research_state": env.research_state()})
    phases: Counter = Counter()
    actions: Counter = Counter()
    started = time.perf_counter()
    error = None
    failed_decision = None
    interrupted = None
    try:
        while env.actor is not None:
            actor = env.actor
            recorder.context = {"step": env.steps, "player": actor,
                                "turn": observation["view"]["turn"], "phase": observation["view"]["phase"]}
            recorder.record({"event": "decision_started", "observation": observation,
                             "state_step": env.steps})
            phases[observation["view"]["phase"]] += 1
            failed_decision = {"player": actor, "step": env.steps,
                               "phase": observation["view"]["phase"], "stage": "policy"}
            action = policies[actor].choose_action(observation)
            recorder.record({"event": "action_selected", "action": action})
            failed_decision.update(action=deepcopy(action), stage="engine")
            result = env.step(actor, action)
            recorder.record({"event": "action_applied", "action": action,
                             "next_step": env.steps, "rewards": result["rewards"],
                             "research_state": env.research_state(), "facts": env.research_event(),
                             "next_observation": env.observe(actor), "next_actor": env.scheduled_actor,
                             "terminated": result["terminated"], "truncated": result["truncated"]})
            actions[action["type"]] += 1
            failed_decision["stage"] = "invariants"
            check_invariants(env)
            failed_decision = None
            observation = result["observation"]
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        # Failures are separate outcomes, never silently replaced with a bot.
        # A custom transport exception may contain credentials/HTTP headers.
        # Persist safe adapter diagnostics, never arbitrary exception text.
        from .jev import JevError
        from .engine import IllegalAction
        error = {"type": type(exc).__name__,
                 "message": str(exc) if isinstance(exc, (JevError, IllegalAction, InvariantError)) else
                            "Episode failed; inspect the recorded decision and failure type."}
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            interrupted = exc
        recorder.record({"event": "episode_failed", "error": error, "failed_decision": failed_decision})
    elapsed = time.perf_counter() - started
    summary = {"scenario": scenario, "players": players, "seed": seed,
               "cities_knights": cities_knights, "turn_rule": turn_rule,
               "max_steps": max_steps, "source_fingerprints": provenance,
               "steps": env.steps, "turn": env.game.turn, "winner": env.game.winner,
               "terminated": env.terminated, "truncated": env.truncated,
               "seconds": round(elapsed, 3), "steps_per_second": round(env.steps / max(elapsed, 1e-9), 2),
               "phases": dict(phases), "actions": dict(actions), "error": error,
               "failed_decision": failed_decision,
               "session_id": recorder.session_id, "session_directory": str(recorder.directory),
               "policies": policy_configs, "usage": recorder.usage_summary(),
               "final_scores": [env.game._score(seat, reveal_vp=True) for seat in range(players)],
               "outcome": "interrupted" if interrupted else "error" if error else
                          "completed" if env.terminated else "truncated",
               "external_policies": [{"seat": seat, "requests": policy.request_count,
                                      "decision_count": len(policy.decisions),
                                      "warning_count": sum(len(d.get("warnings", [])) for d in policy.decisions),
                                      "failures": [{k: deepcopy(v) for k, v in f.items() if k != "response"}
                                                   for f in getattr(policy, "failures", [])]}
                                     for seat, policy in enumerate(policies)
                                     if hasattr(policy, "request_count")]}
    replay = env.replay_record()
    if backend == "rust":summary["engine"] = manifest["engine"]
    recorder.context = {}
    recorder.write_json("replay.json", replay)
    recorder.write_json("summary.json", summary)
    recorder.record({"event": "session_finished", "outcome": summary["outcome"],
                     "winner": summary["winner"], "final_scores": summary["final_scores"],
                     "steps": env.steps, "usage": summary["usage"], "fingerprint": replay["fingerprint"]})
    recorder.finalize()
    if interrupted is not None:
        raise interrupted
    return summary, replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("python", "rust"), default="python")
    parser.add_argument("--scenario", default="new-shores")
    parser.add_argument("--players", type=int, choices=(3, 4, 5, 6), default=3)
    parser.add_argument("--cities-knights", action="store_true", help="Enable Cities & Knights (also combines with Seafarers maps)")
    parser.add_argument("--turn-rule", choices=("paired", "classic"), default="paired",
                        help="5-6 players: paired turns (default) or classic special building (Beta)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--candidate", choices=("weighted-random", "jev"), default="weighted-random")
    parser.add_argument("--jev-state-format", choices=("structured", "compact_json"), default="structured")
    parser.add_argument("--jev-max-requests", type=int, default=100,
                        help="JEV request cap per episode, including failures (only with --candidate jev)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        _environment_class(args.backend)(args.scenario, args.players, args.max_steps,
                     cities_knights=args.cities_knights, turn_rule=args.turn_rule)
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    if args.candidate == "jev":
        from .jev import HttpTransport, JevPolicy
        # Validate credentials/config before creating an experiment directory.
        HttpTransport(max_requests=args.jev_max_requests)

        def candidate_factory(policy_seed):
            return JevPolicy(HttpTransport(max_requests=args.jev_max_requests),
                             state_format=args.jev_state_format, max_requests=args.jev_max_requests)
    else:
        def candidate_factory(policy_seed):
            return RandomPolicy(policy_seed, favor_building=True)
    # Refuse overwrite so an experiment cannot quietly replace its evidence.
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    summaries = []
    for seed in args.seeds:
        for candidate_seat in range(args.players):
            factories = [RandomPolicy] * args.players
            factories[candidate_seat] = candidate_factory
            summary, replay = run_episode(args.scenario, args.players, seed, args.max_steps, factories,
                                          session_dir=args.output / f"seed-{seed}-seat-{candidate_seat}",
                                          cities_knights=args.cities_knights, turn_rule=args.turn_rule, backend=args.backend)
            summary["candidate_seat"] = candidate_seat
            name = f"seed-{seed}-seat-{candidate_seat}.json"
            (args.output / name).write_text(json.dumps(replay, indent=2) + "\n")
            summary["replay"] = name
            summaries.append(summary)
            print(json.dumps({k: v for k, v in summary.items() if k != "external_policies"}), flush=True)
    finished = [s for s in summaries if s["terminated"] and not s["error"]]
    report = {"schema_version": 1, "candidate": args.candidate, "opponents": "uniform-random",
              "episodes": summaries, "completed": len(finished),
              "truncated": sum(s["truncated"] for s in summaries),
              "errors": sum(s["error"] is not None for s in summaries),
              "candidate_wins": sum(s["winner"] == s["candidate_seat"] for s in finished)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
