from __future__ import annotations

import pytest

from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_card_lab import CARD_LAB_CARDS, card_lab_position
from catan_engine.seafarers_server import RoomApplication


def after_setup(scenario, players, seed):
    game = SeafarersGame(scenario, players, seed=seed, board_seed=seed, cities_knights=True)
    bots = [ExpansionBuilder(seed + i) for i in range(players)]
    while game.phase.startswith("setup"):
        seat = game.acting_players[0]
        game.act(seat, bots[seat].choose_action(bot_observation(game, seat)))
    return game


def playable(game, seat):
    return {a["card"] for a in game.view(seat)["legal_actions"] if a["type"] == "play_progress"}


@pytest.mark.parametrize("scenario,players,seed", [("base", 4, 3), ("base", 3, 7), ("new-shores", 4, 1)])
def test_every_progress_card_is_playable_in_the_card_lab(scenario, players, seed):
    game = after_setup(scenario, players, seed)
    lab = card_lab_position(game, 0)
    assert sorted(lab.players[0].progress_cards) == sorted(CARD_LAB_CARDS)
    assert playable(lab, 0) == set(CARD_LAB_CARDS) - {"ALCHEMIST"}
    assert "ALCHEMIST" in playable(card_lab_position(game, 0, before_roll=True), 0)
    # Each card resolves without breaking the position.
    for card in CARD_LAB_CARDS:
        trial = card_lab_position(game, 0, before_roll=card == "ALCHEMIST")
        action = next(a for a in trial.view(0)["legal_actions"] if a.get("card") == card)
        trial.act(0, action)


def test_room_test_mode_loads_the_card_lab_with_a_checkpoint():
    app = RoomApplication(save_dir=None)
    room, host = app.create({"scenario_id": "base", "player_count": 4, "expansions": ["cities_knights"], "seed": 5})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    bot = ExpansionBuilder(1)
    while room.game.phase.startswith("setup"):
        if room.game.acting_players == [0]:
            room.act(host, bot.choose_action(bot_observation(room.game, 0)), room.revision)
        else:
            room.bot_control(host, {"revision": room.revision, "command": "step"})
    room.test_control(host, {"revision": room.revision, "command": "enable"})
    room.test_control(host, {"revision": room.revision, "command": "card_lab"})
    view = room.view(host)
    assert view["test"]["checkpoint"] and view["bots_paused"]
    assert len(view["game"]["you"]["progress_cards"]) == len(CARD_LAB_CARDS)
    room.act(host, next(a for a in view["game"]["legal_actions"] if a.get("card") == "WARLORD"), room.revision)
    room.test_control(host, {"revision": room.revision, "command": "restore"})
    assert "WARLORD" in room.view(host)["game"]["you"]["progress_cards"]
