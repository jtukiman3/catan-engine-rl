"""Private observations and bounded JEV policies for the playable table."""
from __future__ import annotations

import os
from pathlib import Path
import shlex

from .jev import HttpTransport, JevPolicy
from .seafarers import SeafarersGame


def load_jev_key(path: str) -> None:
    """Read a plain-text key or the named entry in an explicitly selected env file."""
    text = Path(path).expanduser().read_text().strip()
    if text and "=" not in text and not any(c.isspace() for c in text) and not text.startswith("#"):
        os.environ["TYPESAFE_API_KEY"] = text
        return
    for line in text.splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() == "TYPESAFE_API_KEY":
            parts = shlex.split(value, comments=True)
            if len(parts) == 1 and parts[0]:
                os.environ["TYPESAFE_API_KEY"] = parts[0]
                return
    raise ValueError("key file must contain a plain-text key or TYPESAFE_API_KEY=...")


def jev_policies(seats: list[int], max_requests: int) -> dict[int, JevPolicy]:
    # One shared transport cap bounds the whole room, including failed requests.
    transport = HttpTransport(max_requests=max_requests)
    return {seat: JevPolicy(transport, state_format="compact_json", max_requests=max_requests)
            for seat in seats}


def bot_observation(game: SeafarersGame, player: int) -> dict:
    """Use the same rule-sanctioned hand revelations as the RL observation."""
    if hasattr(game, "bot_observation"):
        return game.bot_observation(player)
    view = game.view(player)
    own = game.players[player]
    view["you"].update(home_islands=sorted(own.home_islands),
                       settled_islands=sorted(own.settled_islands),
                       island_points=own.island_points,
                       merchant_fleet=own.merchant_fleet.name if own.merchant_fleet else None)
    view["turn_flags"] = {key: getattr(game, key) for key in (
        "played_development_this_turn", "moved_ship_this_turn", "free_routes")}
    if game.cities_knights and game.phase == "progress_choice" and player in game.acting_players:
        pending = game.pending_progress_choice
        view["progress_choice"].update(kind=pending["kind"], actor=pending["actor"],
                                       target=pending["queue"][0])
        if pending["kind"] == "commercial_return":
            view["progress_choice"]["offered"] = pending["offered"].name
        elif pending["kind"] == "spy":
            view["progress_choice"]["revealed_progress_cards"] = list(
                game.players[pending["queue"][0]].progress_cards)
    # Counter-offers (two-round web rooms) are a human negotiation tool; bot policies never make them.
    templates = [a for a in view.pop("legal_actions") if a["type"] != "counter_trade"]
    return {"actor": player, "view": view, "action_templates": templates}
