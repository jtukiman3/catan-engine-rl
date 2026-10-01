from __future__ import annotations

import pytest

from catan_engine import (
    EndTurn,
    Engine,
    EventDie,
    GameState,
    IllegalAction,
    Resource,
    RollDice,
    TurnPhase,
)


def test_roll_is_a_template_but_transition_requires_recorded_outcome(mixed_board, rich_players):
    state = GameState(mixed_board, rich_players)

    assert Engine().legal_actions(state) == (RollDice(),)
    with pytest.raises(IllegalAction, match="requires two dice"):
        Engine().step(state, RollDice())

    rolled = Engine().step(state, RollDice(1, 2, EventDie.POLITICS))
    assert rolled.phase is TurnPhase.ACTION
    assert state.phase is TurnPhase.BEFORE_ROLL


def test_end_turn_advances_player_and_turn(mixed_board, rich_players):
    state = GameState(mixed_board, rich_players, phase=TurnPhase.ACTION, turn=4)

    next_state = Engine().step(state, EndTurn())

    assert (next_state.current_player, next_state.turn, next_state.phase) == (
        1,
        5,
        TurnPhase.BEFORE_ROLL,
    )


def test_seven_is_explicitly_rejected_until_pending_choice_flow_exists(mixed_board, rich_players):
    state = GameState(mixed_board, rich_players)

    with pytest.raises(IllegalAction, match="discard/robber milestone"):
        Engine().step(state, RollDice(3, 4, EventDie.BARBARIAN))


@pytest.mark.parametrize(
    "roll",
    [
        RollDice(True, 2, EventDie.POLITICS),
        RollDice(1.0, 2, EventDie.POLITICS),
        RollDice(0, 2, EventDie.POLITICS),
        RollDice(7, 2, EventDie.POLITICS),
        RollDice(1, 2, Resource.BRICK),
        RollDice(1, 2, "POLITICS"),
    ],
)
def test_roll_rejects_invalid_runtime_values(mixed_board, rich_players, roll):
    state = GameState(mixed_board, rich_players)

    with pytest.raises(IllegalAction, match="requires two dice"):
        Engine().step(state, roll)
