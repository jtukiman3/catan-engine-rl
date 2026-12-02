"""Full research facts first, separately projected into each seat's knowledge.

Transfer policy: https://www.catan.com/faq/catan-boardgame (2026-10-01).
Specified-type trades/monopolies are open; Wedding, Master Merchant, Spy,
Commercial Harbor and random thefts are private to the involved players.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
import random

from .model import plain_copy
from .seafarers import PROGRESS_DECKS


VISIBILITY_VERSION = 1
PUBLIC_MATERIAL_ACTIONS = {
    "setup_settlement", "setup_route", "roll", "choose_gold", "choose_aqueduct",
    "build_route", "build_settlement", "build_city", "buy_development", "play_development",
    "maritime_trade", "accept_trade", "confirm_trade", "move_ship", "build_knight", "activate_knight",
    "promote_knight", "build_wall", "improve_city", "choose_city_loss", "choose_progress",
    "discard_progress", "end_turn",
}


def research_value(value):
    """Readable lossless engine facts; never use this as a fair policy input."""
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, random.Random):
        return {"python_random_state": research_value(value.getstate())}
    if is_dataclass(value):
        return {field.name: research_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key.name if isinstance(key, Enum) else key): research_value(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [research_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [research_value(item) for item in sorted(value, key=repr)]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"unsupported research state: {type(value).__name__}")


def _hand(player):
    return {material.name: count for material, count in {**player.resources, **player.commodities}.items()}


def transition_facts(before, after, actor, action, step):
    """Capture all changes with identity audiences. Counts remain public.

    Net material changes are per player (not guessed causal sub-events). A
    Bishop thief's aggregate receipt is visible only to the thief; each victim
    can see their own loss, without learning other victims' stolen identities.
    """
    kind = action["type"]
    pending = before.pending_progress_choice or {}
    participants = {actor}
    if kind == "steal":
        participants.add(action["victim"])
    elif kind == "commercial_harbor_offer":
        participants.add(action["player"])
    elif kind == "progress_choice":
        participants.update([pending.get("actor", actor), *pending.get("queue", [])[:1]])
    public = kind in PUBLIC_MATERIAL_ACTIONS or (kind == "play_progress" and action.get("card") != "BISHOP")
    private_action_fields = set()
    if kind == "discard":
        private_action_fields = {"resources"}
    elif kind == "discard_progress":
        private_action_fields = {"card"}
    elif kind == "commercial_harbor_offer":
        private_action_fields = {"resource"}
    elif kind == "progress_choice" and pending.get("kind") in {
            "saboteur", "wedding", "master_merchant", "spy", "commercial_return"}:
        private_action_fields = {"cards", "card", "commodity"}
    if pending.get("kind") == "saboteur":
        participants = {actor}
    event = {"step": step, "actor": actor, "turn": before.turn,
             "action": deepcopy(action), "private_action_fields": sorted(private_action_fields),
             "action_visible_to": sorted(participants), "material_changes": [], "card_changes": [],
             "dice": list(after.last_roll) if after.last_roll else None, "event_die": after.last_event}
    for old, new in zip(before.players, after.players):
        previous, current = _hand(old), _hand(new)
        delta = {name: current[name] - count for name, count in previous.items() if current[name] != count}
        if delta:
            audience = set(participants) | {old.id}
            if kind == "play_progress" and action.get("card") == "BISHOP":
                audience = {actor, old.id} if old.id != actor else {actor}
            event["material_changes"].append({"player": old.id, "materials": delta,
                "count_delta": sum(delta.values()), "visible_to": "public" if public else sorted(audience)})
        for family, old_cards, new_cards in (
                ("development", old.development + old.new_development, new.development + new.new_development),
                ("progress", old.progress_cards, new.progress_cards)):
            gains = list((Counter(new_cards) - Counter(old_cards)).elements())
            losses = list((Counter(old_cards) - Counter(new_cards)).elements())
            if gains or losses:
                audience = ({old.id} | participants if pending.get("kind") == "spy" else {old.id})
                event["card_changes"].append({"player": old.id, "family": family,
                    "gained": gains, "lost": losses, "count_delta": len(gains) - len(losses),
                    "visible_to": sorted(audience)})
                if family == "progress":
                    # Colored card backs are public even when identities aren't.
                    tracks = {card: track for track, cards in PROGRESS_DECKS.items() for card in cards}
                    event["card_changes"][-1].update(
                        tracks_gained=dict(Counter(tracks[card] for card in gains)),
                        tracks_lost=dict(Counter(tracks[card] for card in losses)))
    return event


def filter_event(event, viewer: int | None):
    """None means public-only. Metadata and hidden identities are stripped."""
    result = {key: plain_copy(event[key]) for key in ("step", "actor", "turn", "action", "dice", "event_die")}
    if viewer not in event["action_visible_to"]:
        for key in event["private_action_fields"]:
            result["action"].pop(key, None)
    for kind, identity_keys in (("material_changes", ("materials",)), ("card_changes", ("gained", "lost"))):
        result[kind] = []
        for change in event[kind]:
            filtered = {key: plain_copy(value) for key, value in change.items() if key != "visible_to"}
            visible = change["visible_to"] == "public" or viewer in change["visible_to"]
            if not visible:
                for key in identity_keys:
                    filtered.pop(key, None)
            filtered["identity_visible"] = visible
            result[kind].append(filtered)
    return result
