"""Export RL transition rows from the full journal through an explicit visibility layer."""
from copy import deepcopy
import argparse
import json
import gzip
from pathlib import Path

from .visibility import filter_event
from .recording import open_journal


def transitions(directory: str | Path, *, visibility: str = "player"):
    """Yield global-action transitions, not next-own-turn transitions.

    The player projection contains only the acting seat's observation/action,
    visible events and rewards. Omniscient mode additionally includes complete
    pre/post state (including RNG/decks) for research, NOT fair policy inputs.
    Interrupted/failed episodes have no invented terminal outcome or reward.
    """
    if visibility not in {"player", "omniscient"}:
        raise ValueError("visibility must be player or omniscient")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema_version"] != 2:
        raise ValueError("RL export needs recording schema 2; old journals lack next-state data")
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    failed = summary.get("failed_decision") or {}
    pending = None
    research_state = None
    jev = []
    with open_journal(directory) as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["session_id"] != manifest["session_id"]:
                raise ValueError("journal session mismatch")
            if event["event"] == "session_started":
                research_state = event.get("research_state")
            elif event["event"] == "decision_started":
                pending, jev = event, []
                # Early schema-2 journals stored the full pre-state here.
                research_state = event.get("research_state", research_state)
            elif event["event"] == "jev_response":
                jev.append({"request": event["request"], "response": event["response"],
                            "elapsed_seconds": event["elapsed_seconds"]})
            elif event["event"] == "action_applied":
                if pending is None or any(event[key] != pending[key] for key in ("step", "player")):
                    raise ValueError("applied action has no matching decision")
                if failed.get("stage") == "invariants" and failed.get("step") == event["step"]:
                    continue
                row = {"schema_version": 1, "session_id": event["session_id"], "step": event["step"],
                       "transition_kind": "global_action_step", "visibility": visibility,
                       "player": event["player"], "next_actor": event["next_actor"],
                       "observation": pending["observation"], "action": event["action"],
                       "next_observation": event["next_observation"], "rewards": event["rewards"],
                       "terminated": event["terminated"], "truncated": event["truncated"],
                       "bootstrap_allowed": not event["terminated"],
                       "episode_outcome": summary.get("outcome", "unfinished"),
                       "winner": summary.get("winner"),
                       "policy": {key: value for key, value in manifest["policies"][event["player"]].items()
                                  if key != "factory_seed"},
                       "behavior_action_probability": None,
                       "jev_metadata_not_behavior_probabilities": jev,
                       "visible_events": [filter_event(event["facts"], event["player"])]}
                if visibility == "omniscient":
                    if research_state is None:
                        raise ValueError("journal is missing initial research state")
                    row.update(research_state=research_state,
                               next_research_state=event["research_state"], unfiltered_facts=event["facts"])
                yield deepcopy(row)
                research_state = event["research_state"]
                pending, jev = None, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--visibility", choices=("player", "omniscient"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = 0
    opener = (gzip.open(args.output, "xt", encoding="utf-8", compresslevel=3)
              if args.output.suffix == ".gz" else args.output.open("x", encoding="utf-8"))
    with opener as stream:
        for row in transitions(args.session, visibility=args.visibility):
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    print(f"Exported {count} {args.visibility} transitions to {args.output}")


if __name__ == "__main__":
    main()
