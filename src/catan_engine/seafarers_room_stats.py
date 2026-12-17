"""Box scores for web rooms: a complete move log, a verified analysis and per-viewer redaction.

``RoomStats`` is the room's stats log. ``Room._action_event``, the single funnel
for applied decisions, appends every decision in order: humans, all bot
policies, JEV, auto-declined trades and test-mode chosen dice (as injected
rolls). Anything that changes the game outside that funnel (a test position
edit, a checkpoint restore, an imported test case, a recovered room) makes the
box score unavailable with a human-readable reason.

After game over only, ``RoomStats.payload`` replays the log through
``game_stats`` once per room revision, checks the replay against the live game
(winner, turn, true scores, every hand and every building; Rust rooms through
the native end state) and serves a viewer-specific projection. The analyzer's
box score is omniscient, so ``public_box_score`` keeps a whitelist of fields:
everything for the viewer's own seat, public-equivalent counts for the others.
Metric definitions: docs/GAME_STATS.md.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import random
import threading
import time
from typing import Any

from . import game_stats
from .seafarers import SeafarersGame

POLICY_NAMES = {"local": "local", "builder": "Builder", "builder-tuned": "Tuned Builder",
                "builder-classic": "Classic Builder", "lookahead": "Look-ahead Builder", "mcts": "MCTS", "jev": "JEV"}
MAX_ACTION_BYTES = 2048
NOT_OVER = "The box score appears when the game ends."
RECOVERED = "This match was recovered after a server restart without its move history."
INCOMPLETE = "The move history of this game is incomplete."
UNRECORDED = "A move could not be recorded for the box score."
MISMATCH = "The recorded moves did not reproduce the final position, so no numbers are shown."
FAILED = "The box score could not be computed for this game."
INVALIDATED = {
    "apply": "The position was edited in test mode.",
    "restore": "A saved test checkpoint was restored.",
    "import": "A test case was imported.",
}


class RoomStats:
    """Ordered log of every decision applied to one room game, plus the cached analysis."""

    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []
        self.started = False
        self.unavailable: str | None = None
        self.policies: dict[int, list[str]] = {}
        self.detail: str | None = None  # analyzer reason of the last failure; server-side only
        self._pending_words: tuple[int, int] | None = None
        self._cache: tuple[tuple[Any, ...], dict[str, Any]] | None = None  # validated, served
        self._computed: tuple[tuple[Any, ...], dict[str, Any]] | None = None  # last replay, not yet validated
        self._compute = threading.Lock()

    def begin(self) -> None:
        """The game was just created from the room's configuration: the log starts here."""
        self.decisions, self.policies = [], {}
        self.started, self.unavailable, self.detail, self._cache = True, None, None, None
        self._pending_words, self._computed = None, None

    def export_state(self) -> dict[str, Any]:
        """JSON-safe snapshot of the decision log for room save checkpoints."""
        return {
            "started": self.started,
            "unavailable": self.unavailable,
            "policies": {str(k): list(v) for k, v in self.policies.items()},
            "decisions": deepcopy(self.decisions),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a saved decision log after server recovery."""
        self.started = bool(state.get("started", False))
        self.unavailable = state.get("unavailable")
        self.policies = {int(k): list(v) for k, v in (state.get("policies") or {}).items()}
        self.decisions = deepcopy(state.get("decisions") or [])
        self.detail, self._cache, self._computed, self._pending_words = None, None, None, None

    def invalidate(self, reason: str) -> None:
        """State changed outside logged decisions; the first reason sticks."""
        if self.unavailable is None:
            self.unavailable = reason
        self.decisions, self._cache, self._computed, self._pending_words = [], None, None, None

    def bot_step(self, game: Any, player: int) -> Any:
        """``game.bot_step(player)``, noting the RNG words the bot's own choice drew.

        ``SeafarersGame.bot_step`` draws its choice from the game's RNG and then
        calls ``act``. The replay applies only the logged move, so it must first
        draw the same number of words (``rng_words``) to keep later dice and
        thefts identical. ``act`` is observed for this one call, not changed.
        """
        self._pending_words = None
        if not isinstance(game, SeafarersGame) or not self.started or self.unavailable is not None:
            return game.bot_step(player)
        rng, chosen = game.rng, []
        before = rng.getstate()
        previous = game.__dict__.get("act")
        apply = previous or getattr(type(game), "act").__get__(game)

        def observed_act(*args: Any, **kwargs: Any) -> Any:
            if not chosen:
                chosen.append(rng.getstate())
            return apply(*args, **kwargs)

        game.__dict__["act"] = observed_act
        try:
            action = game.bot_step(player)
        except BaseException:
            if rng.getstate() != before:  # drawn, but no move will be logged
                self.invalidate(UNRECORDED)
            raise
        finally:
            if previous is None:
                game.__dict__.pop("act", None)
            else:
                game.__dict__["act"] = previous
        try:
            self._pending_words = (player, rng_words(before, chosen[0] if chosen else rng.getstate()))
        except ValueError:
            self.invalidate(UNRECORDED)
        return action

    def record(self, room: Any, player: int, action: Any, *, chosen_dice: bool = False) -> None:
        """Append one applied decision. Never raises: a failure only withholds the box score."""
        pending, self._pending_words = self._pending_words, None
        if not self.started or self.unavailable is not None:
            return
        try:
            game = room.game
            if chosen_dice:
                if pending is not None:
                    raise ValueError("a bot choice was not followed by its move")
                dice, event = _last_roll(game, player)
                decision: dict[str, Any] = {"player": player, "roll": dice, "event": event}
            else:
                if not isinstance(action, dict):
                    raise TypeError("applied action is not an object")
                # Real actions are tiny; ignored padding must not grow the log.
                if len(json.dumps(action, default=str)) > MAX_ACTION_BYTES:
                    raise ValueError("applied action is too large to keep")
                decision = {"player": player, "action": deepcopy(action)}
                if pending is not None:
                    if pending[0] != player:
                        raise ValueError("a bot choice was not followed by its move")
                    decision["rng_words"] = pending[1]
            seat = room.seats[player]
            if seat and seat.get("bot") and not chosen_dice:
                policy = seat.get("bot_policy") or "local"
                used = self.policies.setdefault(player, [])
                if policy not in used:
                    used.append(policy)
            self.decisions.append(decision)
            self._cache = None
        except Exception:
            self.invalidate(UNRECORDED)

    def labels(self, room: Any) -> list[str]:
        result = []
        for index, seat in enumerate(room.seats):
            name = (seat or {}).get("name") or f"Player {index + 1}"
            if seat and seat.get("bot"):
                used = self.policies.get(index) or [seat.get("bot_policy") or "local"]
                name = f"{name} ({'/'.join(POLICY_NAMES.get(p, p) for p in used)} bot)"
            result.append(name)
        return result

    def reason(self, room: Any) -> str | None:
        """Why there is no box score for this room, or None."""
        if not self.started:
            return RECOVERED if getattr(room, "recovered", False) else INCOMPLETE
        return self.unavailable

    def result(self, room: Any) -> dict[str, Any]:
        """The full omniscient result after game over (cached per revision). Never served as is."""
        for _ in range(3):
            with room.lock:
                gate = self._gate(room)
                if gate is not None:
                    return gate
                key = (room.revision, len(self.decisions), id(room.game))
                if self._cache is not None and self._cache[0] == key:
                    return self._cache[1]
                try:
                    record = room_record(room, self.decisions, self.labels(room))
                    end_state = live_end_state(room.game, room.player_count)
                except Exception as error:
                    self.detail = f"{type(error).__name__}: {error}"
                    return {"status": "unavailable", "reason": FAILED}
                words = [d.get("rng_words", 0) for d in self.decisions if "action" in d]
            # The replay runs outside the room lock so play and polling continue, and
            # once for concurrent viewers. Never take the room lock inside _compute.
            with self._compute:
                # A viewer that waited here reuses the replay another viewer just made.
                done = next((slot[1] for slot in (self._cache, self._computed) if slot and slot[0] == key), None)
                if done is not None:
                    result = done
                else:
                    box = analyze_room(record, end_state, words)
                    if box.get("status") == "ok":
                        result = {"status": "ok", "box_score": box}
                    else:
                        self.detail = box.get("reason")
                        result = {"status": "unavailable",
                                  "reason": MISMATCH if box.get("status") == "unreproducible" else FAILED}
                    self._computed = (key, result)
            # Serve it only if the room did not move on (a restore, an edit) meanwhile.
            with room.lock:
                if self._gate(room) is None and (room.revision, len(self.decisions), id(room.game)) == key:
                    self._cache = (key, result)
                    return result
        with room.lock:
            return self._gate(room) or {"status": "unavailable", "reason": FAILED}

    def _gate(self, room: Any) -> dict[str, Any] | None:
        """The answer when there is nothing to analyze (call with the room lock held)."""
        game = room.game
        if not room.started or game is None or getattr(game, "winner", None) is None:
            return {"status": "not_over", "reason": NOT_OVER}
        reason = self.reason(room)
        return {"status": "unavailable", "reason": reason} if reason else None

    def payload(self, room: Any, viewer: int | None) -> dict[str, Any]:
        """What ``viewer`` (a seat, or None for a spectator) may see."""
        result = self.result(room)
        if result["status"] != "ok":
            return result
        return {"status": "ok", "box_score": public_box_score(result["box_score"], viewer)}


# ---------- record, verification and replay ----------

def _last_roll(game: Any, player: int) -> tuple[list[int], str | None]:
    """Dice and C&K event of the roll that was just resolved (the room's own game or its view)."""
    if isinstance(game, SeafarersGame):
        dice, event = game.last_roll, game.last_event
    else:
        view = game.view(player)
        dice, event = view.get("last_roll"), view.get("event_die")
    if not dice or len(dice) != 2:
        raise ValueError("no resolved roll")
    if not getattr(game, "cities_knights", False):
        return [int(dice[0]), int(dice[1])], None
    if not isinstance(event, str):
        raise ValueError("no resolved event die")
    return [int(dice[0]), int(dice[1])], event


def room_record(room: Any, decisions: list[dict[str, Any]], labels: list[str]) -> game_stats.GameRecord:
    """The room's configuration as a replayable record (the room built its game the same way)."""
    options = {key: True for key in ("random_desert", "friendly_robber", "random_start") if room.options.get(key)}
    if getattr(room.game, "board_seed", None) is not None:
        options.pop("random_desert", None)  # superseded by the random board (as Room.start does)
    if getattr(room.game, "trade_review", False):
        options["trade_review"] = True  # two-round player trades change what accept_trade does
    return game_stats.GameRecord(
        scenario=room.scenario_id, players=room.player_count, seed=room.seed,
        decisions=[{key: value for key, value in d.items() if key != "rng_words"} for d in decisions],
        cities_knights="cities_knights" in room.expansions, target_score=room.target_score,
        domestic_trade=room.options.get("domestic_trade", True),
        turn_rule=room.options.get("turn_rule", "paired"), options=options, labels=labels,
        engine="python" if room.backend == "python" else game_stats.NATIVE_ENGINE,
        source=f"room {room.code}", adapter="room",
        # A random board room records its layout seed; the game itself says whether it has one.
        board_seed=getattr(room.game, "board_seed", None))


def live_end_state(game: Any, players: int) -> dict[str, Any]:
    """Winner, turn, true scores, hands and buildings of the live room game."""
    if isinstance(game, SeafarersGame):
        return game_stats.python_end_state(game)
    if hasattr(game, "native"):
        return game_stats.native_end_state(game, players)
    raise TypeError(f"cannot read the end state of {type(game).__name__}")


def rng_words(before: tuple, after: tuple) -> int:
    """32-bit words a Mersenne Twister drew between two of its states.

    ``random.Random`` draws whole words (``getrandbits(k <= 32)`` one, ``random()``
    two), so the count alone reproduces the later state.
    """
    start, end = before[1][624], after[1][624]
    if before[1][:624] == after[1][:624]:
        candidates = [end - start]
    else:  # the key was regenerated (twisted) once or more in between
        candidates = [624 - start + end + 624 * twists for twists in range(8)]
    probe = random.Random()
    for words in candidates:
        if words < 0:
            continue
        probe.setstate(before)
        if words:
            probe.getrandbits(32 * words)
        if probe.getstate() == after:
            return words
    raise ValueError("the RNG states are not a short draw apart")


class _ReplayGame(SeafarersGame):
    """Private replay instance: draws a local bot's RNG words before applying its logged move."""

    def act(self, player_id: int, action: dict[str, Any]) -> None:
        queue = self.__dict__.get("_stats_rng_words")
        words = queue.popleft() if queue else 0
        if words:
            self.rng.getrandbits(32 * words)
        return SeafarersGame.act(self, player_id, action)


def analyze_room(record: game_stats.GameRecord, end_state: dict[str, Any], words: list[int]) -> dict[str, Any]:
    """Replay the room log and verify it against the live end state. Never raises.

    ``words`` holds, per logged action (injected rolls excluded), the RNG words
    a local bot's choice drew before that action was applied.
    """
    record.expected = {"steps": len(record.decisions), "winner": end_state["winner"], "turns": end_state["turns"],
                       "true_scores": end_state["true_scores"], "native_end_state": end_state}
    started = time.perf_counter()
    try:
        game = game_stats._new_game(record)
    except Exception as error:
        return {"status": "unsupported", "reason": f"{type(error).__name__}: {error}"}
    game.__class__ = _ReplayGame
    game.__dict__["_stats_rng_words"] = deque(words)
    # game_stats._run is the analyzer's own entry with a caller-built game; analyze()
    # would build a plain SeafarersGame that cannot draw the bots' RNG words.
    box = game_stats._run(record, game, verify=True, ledger=False, started=started)
    if box.get("status") == "ok":
        box["verified"] = ["live_end_state" if name == "native_end_state" else name.replace("native.", "live.")
                           for name in box["verified"]]
    return box


# ---------- per-viewer redaction ----------

# Kept for every seat: public play, or revealed when the game ends (true VP and VP sources).
PUBLIC_FIELDS: dict[str, tuple[str, ...] | None] = {
    "outcome": ("won", "vp", "margin_to_winner", "margin_to_best_rival", "own_turns", "special_turns",
                "idle_turns"),
    "vp_sources": None,
    "awards": None,
    "dice": ("chosen_rolls", "waterfall", "nominal_by_material", "produced_by_material", "luck",
             "zero_production_rolls"),
    "blocking": ("blocked_rolls", "cards_blocked", "roll_opportunities_exposed", "robber_placed_on_you",
                 "pirate_placed_on_you", "shortage_misses", "cards_missed_shortage"),
    "transfers": ("random_theft", "random_theft_origin", "coercive", "card_theft_spy", "forced_discards",
                  "robber_moves", "pirate_moves"),
    # Explicit: trading.detail (per-trade research records) stays on the server.
    "trading": ("bank_by_rate", "bank_cards_given", "bank_cards_received", "discount_saved", "player",
                "player_cards_given", "player_cards_received", "harbor_exchanges"),
    "building": ("counts", "paid_routes", "free_routes", "roads_on_board", "ships_on_board", "settlements_on_board",
                 "cities_on_board", "new_islands", "first_island_turn", "fog_revealed", "longest_route"),
    "inventory": None,
    "cards": ("development_played", "knights_played", "progress_drawn", "progress_played", "event_die", "knights",
              "barbarian_defence", "defender_awards", "city_loss_exposure", "cities_lost", "improvements",
              "metropolises", "walls", "progress_value", "improvement_value"),
    "efficiency": None,
}
# Card identities only the owner (or the other party) saw: full for the viewer, a count for others.
PRIVATE_FIELDS: dict[str, tuple[str, ...]] = {
    "stolen_cards": ("transfers", "random_theft_cards", "gained"),
    "lost_cards": ("transfers", "random_theft_cards", "lost"),
    "discarded_cards": ("flow", "out", "discard"),
    "final_hand": ("flow", "final_hand"),
    "development_bought": ("cards", "development_bought"),
    "development_unplayed": ("cards", "development_unplayed"),
    "progress_drawn_cards": ("cards", "progress_drawn_cards"),
    "progress_discarded": ("cards", "progress_discarded"),
    "progress_unplayed": ("cards", "progress_unplayed"),
}
GAME_FIELDS = ("scenario", "players", "cities_knights", "target_score", "turns", "rolls", "winner", "steps",
               "dice_histogram", "truncated")


def _lookup(value: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _public_seat(seat: dict[str, Any], full: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"seat": seat["seat"], "label": seat["label"]}
    for group, keys in PUBLIC_FIELDS.items():
        source = seat.get(group)
        if not isinstance(source, dict):
            continue
        result[group] = deepcopy(source if keys is None else {k: source[k] for k in keys if k in source})
    totals = _lookup(seat, ("flow", "totals"))
    if isinstance(totals, dict):
        result["flow_totals"] = dict(totals)
    private: dict[str, Any] = {}
    for name, path in PRIVATE_FIELDS.items():
        parent = _lookup(seat, path[:-1])
        # Flow causes are sparse (no discards: no key); C&K-only card fields are absent otherwise.
        if not isinstance(parent, dict) or (path[-1] not in parent and path[0] != "flow"):
            continue
        value = parent.get(path[-1]) or {}
        private[name] = dict(value) if full else sum(int(n) for n in value.values())
    result["private"] = private
    result["redacted"] = not full
    return result


def public_box_score(box: dict[str, Any], viewer: int | None) -> dict[str, Any]:
    """Project an omniscient box score onto what ``viewer`` may see (None: a spectator).

    Only whitelisted fields leave the server; the ledger never does. The
    viewer's own seat keeps its private card identities. Other seats keep
    public-equivalent information only: totals stay, and every private
    per-card breakdown (theft, discards, final hand, unrevealed development and
    progress cards) collapses to a count.
    """
    game = box.get("game", {})
    return {
        "viewer": viewer,
        "verified": list(box.get("verified", [])),
        "game": {key: deepcopy(game[key]) for key in GAME_FIELDS if key in game},
        "seats": [_public_seat(seat, full=viewer is not None and seat.get("seat") == viewer)
                  for seat in box.get("seats", [])],
    }
