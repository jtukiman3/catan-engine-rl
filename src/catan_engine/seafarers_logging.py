"""Public action descriptions shared by human and bot room events.

Only explicitly public fields belong here: never log raw actions, drawn cards,
discard contents, or the identity of a stolen card.
"""
from typing import Any


def bundle(cards: dict[str, int]) -> str:
    return ", ".join(f"{count} {name.lower().replace('_', ' ')}"
                     for name, count in cards.items() if count) or "nothing"


def public_vp_changes(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare only public components, never a seat's private/revealed score.

    Award losses can affect opponents, and separate sources can cancel out.
    Card points are deliberately excluded, including at the game-over reveal.
    """
    old_players = {p["id"]: p for p in before.get("players", [])}
    changes = []
    for player in after.get("players", []):
        old = old_players.get(player["id"], {}).get("public_score_breakdown")
        new = player.get("public_score_breakdown")
        if old is None or new is None:
            continue
        sources = [{"source": source, "delta": new[source] - old.get(source, 0)}
                   for source in new if source != "Progress cards" and new[source] != old.get(source, 0)]
        if sources:
            changes.append({"player": player["id"], "delta": sum(s["delta"] for s in sources),
                            "before": sum(value for key, value in old.items() if key != "Progress cards"),
                            "after": sum(value for key, value in new.items() if key != "Progress cards"),
                            "sources": sources})
    return changes


CITY_ABILITIES = {"SCIENCE": "Aqueduct", "TRADE": "Trading House", "POLITICS": "Fortress"}


def public_improvement_changes(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    """Public track advances, shared by ordinary improvements and Crane."""
    old_players = {p["id"]: p for p in before.get("players", [])}
    changes = []
    for player in after.get("players", []):
        old = old_players.get(player["id"], {}).get("improvements", {})
        for track, level in player.get("improvements", {}).items():
            previous = old.get(track, 0)
            if level > previous:
                changes.append({"player": player["id"], "track": track, "before": previous,
                                "after": level, "ability": CITY_ABILITIES.get(track) if previous < 3 <= level else None})
    return changes


def public_action_cue(action: dict[str, Any]) -> dict[str, Any]:
    """Allowlisted public locations for animation; never copy the raw action."""
    kind = action.get("type", "action")
    cue: dict[str, Any] = {"type": kind, "targets": []}
    if kind in {"play_development", "play_progress"}:
        cue["card"] = action.get("card", "")
    public_placements = {"setup_settlement", "setup_route", "build_route", "build_settlement", "build_city",
                         "build_wall", "build_knight", "activate_knight", "promote_knight", "move_ship",
                         "move_knight", "displace_knight", "retreat_knight", "move_token", "chase_token",
                         "play_progress"}
    if kind in public_placements:
        for key, target_kind in (("from_edge", "edge"), ("edge", "edge"), ("to_edge", "edge"),
                                 ("from_vertex", "vertex"), ("vertex", "vertex"), ("to_vertex", "vertex"),
                                 ("hex", "hex"), ("hex_a", "hex"), ("hex_b", "hex")):
            if isinstance(action.get(key), str):
                cue["targets"].append({"kind": target_kind, "id": action[key]})
    return cue


def public_map_changes(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    """Small public board deltas, reusing the actor views already made for logging.

    Never retain a complete view: it includes the actor's private cards and choices.
    Only changed, explicitly allowlisted map fields enter the shared room log.
    """
    changes = []

    def compare(entity, kind, old, new):
        for location in sorted(old.keys() | new.keys()):
            if old.get(location) != new.get(location):
                changes.append({"entity": entity, "kind": kind, "id": location,
                                "before": old.get(location), "after": new.get(location)})

    for field, entity, kind, keys in (
        ("routes", "route", "edge", ("owner", "kind")),
        ("buildings", "building", "vertex", ("owner", "kind")),
        ("knights", "knight", "vertex", ("owner", "level", "active")),
    ):
        states = [{location: {key: value[key] for key in keys if key in value}
                   for location, value in view.get(field, {}).items()} for view in (before, after)]
        compare(entity, kind, *states)
    for field, entity in (("walls", "wall"), ("metropolis_tracks", "metropolis")):
        states = []
        for view in (before, after):
            states.append({v: {"owner": view.get("buildings", {}).get(v, {}).get("owner"),
                               **({"track": view[field][v]} if field == "metropolis_tracks" else {})}
                           for v in view.get(field, [])})
        compare(entity, "vertex", *states)
    for field, entity in (("robber_hex", "robber"), ("pirate_hex", "pirate"), ("merchant", "merchant")):
        states = []
        for view in (before, after):
            value = view.get(field)
            location = value.get("hex") if isinstance(value, dict) else value
            states.append({location: {"owner": value.get("owner")} if isinstance(value, dict) else {}}
                          if location else {})
        compare(entity, "hex", *states)
    states = []
    for view in (before, after):
        states.append({location: {"terrain": tile.get("terrain"), "number": tile.get("number")}
                       for location, tile in view.get("layout", {}).get("hexes", {}).items()})
    compare("tile", "hex", *states)
    return changes


def action_description(before: dict[str, Any], action: dict[str, Any] | None,
                       after: dict[str, Any]) -> dict[str, Any]:
    action = action or {}
    kind = action.get("type", "action")
    details = []
    category = "choice"
    summary = f"Completed {kind.replace('_', ' ')}."
    if kind == "roll":
        dice = after.get("last_roll") or []
        category = "roll"
        summary = f"Rolled {' + '.join(map(str, dice))} = {sum(dice)}."
        if after.get("event_die"):
            details.append(f"Event die: {after['event_die'].lower()}.")
        old_counts = {p["id"]: p["public_hand_count"] for p in before.get("players", [])}
        for player in after.get("players", []):
            gain = player["public_hand_count"] - old_counts.get(player["id"], player["public_hand_count"])
            if gain > 0:
                details.append(f"Player {player['id'] + 1} collected {gain} card{'s' if gain != 1 else ''}.")
        if sum(dice) == 7:
            details.append("Seven: resolve discards and the robber/pirate when applicable.")
    elif kind in {"setup_settlement", "build_settlement", "build_city", "setup_route", "build_route", "build_wall", "build_knight", "promote_knight", "activate_knight", "improve_city"}:
        category = "build"
        summary = {
            "setup_settlement": "Placed a starting settlement.", "build_settlement": "Built a settlement.",
            "build_city": "Upgraded a settlement to a city.", "build_wall": "Built a city wall.",
            "build_knight": "Recruited a knight.", "promote_knight": "Promoted a knight.",
            "activate_knight": "Activated a knight.", "improve_city": f"Improved {str(action.get('track', 'a city')).lower()}.",
        }.get(kind, f"Built a {str(action.get('kind', 'route')).lower()}.")
        layout = before.get("layout", {})
        vertices = [action["vertex"]] if action.get("vertex") else []
        edge = layout.get("edges", {}).get(action.get("edge"))
        if edge:
            vertices = [edge["a"], edge["b"]]
        neighbors = [f"{tile['terrain'].lower()}{' ' + str(tile['number']) if tile.get('number') else ''}"
                     for tile in layout.get("hexes", {}).values()
                     if vertices and all(v in tile.get("vertices", []) for v in vertices)]
        if neighbors:
            details.append("Beside " + " / ".join(neighbors) + ".")
    elif kind == "maritime_trade":
        category = "trade"
        give, get = action["give"], action["get"]
        old = {**before["you"].get("resources", {}), **before["you"].get("commodities", {})}
        new = {**after["you"].get("resources", {}), **after["you"].get("commodities", {})}
        summary = f"Traded {old[give] - new[give]} {give.lower()} for {new[get] - old[get]} {get.lower()} with the bank."
    elif kind in {"propose_trade", "accept_trade", "reject_trade", "cancel_trade", "counter_trade", "confirm_trade"}:
        category = "trade"
        trade = after.get("pending_trade") if kind == "propose_trade" else before.get("pending_trade")
        two_round = bool(trade and "responses" in trade)
        summary = {"propose_trade": "Offered a trade.", "accept_trade": "Accepted the trade.", "reject_trade": "Declined the trade.",
                   "cancel_trade": "Cancelled the trade offer.", "counter_trade": "Made a counter-offer.",
                   "confirm_trade": "Completed a trade."}[kind]
        if kind == "propose_trade" and trade and two_round and not any(trade["receive"].values()):
            summary = "Asked for offers."
            details.append(f"Offering {bundle(trade['give'])}; other players name what they would give.")
            trade = None
        if kind == "cancel_trade":
            details.append("No offer taken; no cards changed hands." if two_round and trade.get("responses") else "Offer withdrawn; no cards changed hands.")
        elif kind == "counter_trade":
            details.append(f"Would give {bundle(action.get('give') or {})} for {bundle(action.get('receive') or {})}.")
        elif kind == "confirm_trade":
            partner = action.get("player")
            response = next((r for r in trade.get("responses", []) if r.get("player") == partner), {}) if trade else {}
            terms = response if response.get("status") == "countered" else (trade or {})
            details.append(f"Player {before['you']['id'] + 1} gives {bundle(terms.get('give') or {})}; "
                           f"Player {partner + 1 if isinstance(partner, int) else '?'} gives {bundle(terms.get('receive') or {})}.")
        elif kind == "accept_trade" and two_round:
            details.append(f"Waiting for Player {trade['from'] + 1} to confirm.")
        elif trade:
            if trade["to"] == "all":
                if kind == "propose_trade":
                    details.append(f"Offered to everyone: {bundle(trade['give'])} for {bundle(trade['receive'])}.")
                elif kind == "accept_trade":
                    details.append(f"Player {trade['from'] + 1} gives {bundle(trade['give'])}; Player {before['you']['id'] + 1} gives {bundle(trade['receive'])}.")
                else:
                    details.append("Other players may still respond." if after.get("pending_trade") else "Everyone declined; no cards changed hands.")
            else:
                details.append(f"Player {trade['from'] + 1} gives {bundle(trade['give'])}; Player {trade['to'] + 1} gives {bundle(trade['receive'])}.")
    elif kind == "end_turn":
        category = "turn"
        summary = "Ended the turn." if after.get("current_player") != before.get("current_player") else "Requested to end the turn; a choice is still required."
        extension = after.get("paired_turn") or after.get("special_build")
        if (before.get("special_build") or {}).get("is_special"):
            summary = "Ended the special building phase."
        if after.get("current_player") != before.get("current_player") and extension and after.get("winner") is None:
            next_phase = ("classic special building (Beta)" if after.get("special_build")
                          else "a special action turn (bank trades only)") if extension["is_special"] else "a normal turn (roll dice)"
            details.append(f"Player {after['current_player'] + 1} begins {next_phase}.")
        elif after.get("current_player") != before.get("current_player") and after.get("winner") is None:
            details.append(f"Player {after['current_player'] + 1} is next.")
    elif kind in {"play_development", "play_progress", "buy_development"}:
        category = "card"
        summary = "Bought a development card." if kind == "buy_development" else f"Played {str(action.get('card', 'a card')).replace('_', ' ').title()}."
        if action.get("card") == "ALCHEMIST":
            dice = after.get("last_roll") or []
            details.append(f"Chose {' + '.join(map(str, dice))} = {sum(dice)}.")
    elif kind == "discard":
        count = sum(action.get("resources", {}).values())
        summary = f"Discarded {count} card{'s' if count != 1 else ''}."
    elif kind == "steal":
        category = "move"
        victim = action.get("victim")
        summary = f"Stole a card from Player {victim + 1}." if isinstance(victim, int) else "Finished the steal choice."
    elif kind in {"move_token", "chase_token", "move_ship", "move_knight", "displace_knight"}:
        category = "move"
        summary = {"move_ship": "Moved a ship.", "move_knight": "Moved a knight.",
                   "displace_knight": "Displaced a knight.", "chase_token": "Chased away a robber or pirate."}.get(kind, f"Moved the {action.get('token', 'token')}.")
    elif kind == "choose_gold":
        summary = "Chose resources from gold."
    elif kind == "move_number_token":
        category, summary = "move", f"Moved a {action.get('number')} from the home island to a new island."
    elif kind == "choose_progress":
        category, summary = "card", "Drew a progress card."
    elif kind == "discard_progress":
        category, summary = "card", "Returned a progress card."

    # Include public outcomes (island bonuses, discoveries, attacks and wins),
    # excluding messages that merely repeat the action description.
    old_log, new_log = before.get("log", []), after.get("log", [])
    overlap = min(len(old_log), len(new_log))
    while overlap and old_log[-overlap:] != new_log[:overlap]:
        overlap -= 1
    for message in new_log[overlap:]:
        if any(word in message for word in ("(+", "discovered", "won the game", "barbarians", "Setup complete", "revealed",
                                            "number token supply")):
            details.append(message)
    improvements = public_improvement_changes(before, after)
    for change in improvements:
        if change["ability"]:
            details.append(f"Player {change['player'] + 1} unlocked {change['ability']} ({change['track'].title()} level 3).")
    return {"summary": summary, "details": details, "category": category,
            "improvement_changes": improvements,
            "cue": public_action_cue(action),
            "map_changes": public_map_changes(before, after),
            "vp_changes": public_vp_changes(before, after),
            "turn": before.get("turn", 0), "phase": before.get("phase", "")}
