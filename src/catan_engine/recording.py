"""Local research journals. These contain private hands, never room/public logs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import gzip
import math
import os
import shutil
from pathlib import Path
from uuid import uuid4


def _json_safe(value):
    # Preserve malformed numeric provider values without creating invalid JSON
    # or losing the diagnostic to a second serialization failure.
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_nonfinite_number": repr(value)}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class SessionRecorder:
    """Append and sync every event before continuing; refuse existing sessions.

    A killed process can leave an incomplete final line. All complete JSONL
    lines remain useful; a request without a response has unknown billing.
    """

    def __init__(self, directory: Path | str | None = None):
        self.session_id = uuid4().hex
        self.directory = (Path(directory) if directory is not None else
                          Path("work/policy-sessions") / self.session_id)
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.context: dict = {}
        self.sequence = 0
        self.requests = 0
        self.responses_with_usage = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.closed = False

    def record(self, event: dict) -> None:
        if self.closed:
            raise ValueError("session journal is finalized")
        entry = {"schema_version": 2, "session_id": self.session_id,
                 "sequence": self.sequence,
                 "recorded_at": datetime.now(timezone.utc).isoformat(),
                 **self.context, **event}
        # Only payloads are passed here, never transport headers or credentials.
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_json_safe(entry), separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.sequence += 1
        if event["event"] == "jev_request":
            self.requests += 1
        elif event["event"] == "jev_response":
            response = event["response"]
            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            if isinstance(usage, dict) and all(type(usage.get(key)) is int and usage[key] >= 0
                                              for key in ("input_tokens", "output_tokens")):
                self.responses_with_usage += 1
                self.input_tokens += usage["input_tokens"]
                self.output_tokens += usage["output_tokens"]

    def write_json(self, name: str, value: dict) -> None:
        target = self.directory / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(_json_safe(value), indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)

    def finalize(self) -> None:
        """Keep live recording simple; compress once when the episode ends.

        Retain the recoverable plain journal until the compressed replacement
        has been completely written and synced. Interrupted compression loses
        no events. gzip is readable with standard command-line/Python tools.
        """
        if self.closed:
            return
        compress_journal(self.directory)
        self.closed = True

    def usage_summary(self) -> dict:
        return {"requests": self.requests, "responses_with_usage": self.responses_with_usage,
                "requests_without_usage": self.requests - self.responses_with_usage,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "estimated_known_cost_usd": self.input_tokens * 0.042 / 1_000_000,
                "pricing": {"input_usd_per_million": 0.042, "output_usd_per_million": 0,
                            "as_of": "2026-10-01", "model": "jev-1.13.0",
                            "source": "https://docs.typesafe.ai/models"},
                "cost_note": "Estimate at the recorded Jev 1.13 rate, not an invoice; "
                             "requests without usage may still be billed."}


def compress_journal(directory: Path | str) -> None:
    """Compress a finished plain journal, preserving the source until success."""
    root = Path(directory)
    source, temporary = root / "events.jsonl", root / "events.jsonl.gz.tmp"
    if not source.exists():
        return
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        with gzip.GzipFile(fileobj=outgoing, mode="wb", compresslevel=3, mtime=0) as compressed:
            shutil.copyfileobj(incoming, compressed)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    temporary.replace(root / "events.jsonl.gz")
    source.unlink()


def open_journal(directory: Path | str):
    """Readable text stream for a live/plain or finished/gzipped journal."""
    root = Path(directory)
    plain = root / "events.jsonl"
    return (plain.open(encoding="utf-8") if plain.exists() else
            gzip.open(root / "events.jsonl.gz", "rt", encoding="utf-8"))


def recover_replay(directory: Path | str) -> dict:
    """Rebuild the durably recorded action prefix after a killed process.

    Ignores only an unterminated final JSONL line. Corrupt complete lines or
    non-contiguous applied steps fail explicitly. Does not call any policies.
    """
    from .rl import SeafarersEnv

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema_version"] not in (1, 2):
        raise ValueError("unsupported recording schema")
    env_class = SeafarersEnv
    if manifest.get("engine") is not None:
        from .rust_backend import ENGINE, RustSeafarersEnv
        if manifest["engine"] != ENGINE:
            raise ValueError("unsupported journal engine")
        env_class = RustSeafarersEnv
    env = env_class(manifest["scenario"], manifest["players"], manifest["max_steps"],
                      cities_knights=manifest.get("cities_knights", False),
                      turn_rule=manifest.get("turn_rule", "paired"))
    env.reset(seed=manifest["seed"])
    with open_journal(root) as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["session_id"] != manifest["session_id"]:
                raise ValueError("journal session mismatch")
            if event["event"] == "action_applied":
                if event["step"] != env.steps or event["next_step"] != env.steps + 1:
                    raise ValueError("journal action sequence mismatch")
                env.step(event["player"], event["action"])
                if "research_state" in event and env.fingerprint() != event["research_state"]["fingerprint"]:
                    raise ValueError("journal state fingerprint mismatch")
            elif event["event"] == "session_finished" and env.fingerprint() != event["fingerprint"]:
                raise ValueError("journal final fingerprint mismatch")
    return env.replay_record()
