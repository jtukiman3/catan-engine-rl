"""Independent fault-injection checks for the user-visible rule verifier."""

from copy import deepcopy

import pytest

from catan_engine import Commodity, Engine, Resource
from catan_engine.actions import ChooseGoldResource, MoveKnight, MoveShip, RollDice
from catan_engine.sandbox import SandboxApplication


@pytest.mark.parametrize("fault", ["extra_paper", "extra_gold", "active_moved_knight",
                                  "paid_ship_move", "unmoved_ship", "wrong_defender_reward", "crash"])
def test_report_detects_deliberately_wrong_engine_results(monkeypatch, fault):
    from catan_engine.verification import run_suite

    original = Engine.step
    injected = []

    def corrupt(self, state, action):
        result = original(self, state, action)
        if fault == "extra_paper" and isinstance(action, RollDice):
            result.players[0].commodities[Commodity.PAPER] += 1
        elif fault == "extra_gold" and isinstance(action, ChooseGoldResource):
            result.players[action.player].resources[action.resource] += 1
        elif fault == "active_moved_knight" and isinstance(action, MoveKnight):
            result.board.knights[action.destination_vertex].active = True
        elif fault == "paid_ship_move" and isinstance(action, MoveShip):
            result.player.resources[Resource.WOOL] -= 1
        elif fault == "unmoved_ship" and isinstance(action, MoveShip):
            result.board.routes = deepcopy(state.board.routes)
        elif fault == "wrong_defender_reward" and isinstance(action, RollDice) and state.barbarian_distance == 1:
            result.players[0].defender_points += 9
        elif fault == "crash" and isinstance(action, RollDice):
            raise RuntimeError("Deliberate verifier acceptance-test fault")
        else:
            return result
        injected.append(type(action).__name__)
        return result

    monkeypatch.setattr(Engine, "step", corrupt)
    report = run_suite()
    if fault != "crash":
        assert injected, "The intended rule was never exercised"
    assert report["ok"] is False
    assert report["summary"]["failed"] > 0
    failures = [result for result in report["results"] if result["status"] == "fail"]
    assert failures
    assert any(result["error"] or result["actual"] != result["expected"] for result in failures)


def test_report_detects_missing_pirate_build_prohibition(monkeypatch):
    from catan_engine.verification import run_suite

    monkeypatch.setattr(Engine, "_pirate_blocks", lambda *args: False)
    report = run_suite()
    result = next(r for r in report["results"] if r["id"] == "pirate-blocks-construction")
    assert result["status"] == "fail"
    assert result["actual"]["pirate_blocked_ship_rejected"] is False


def test_running_verification_is_repeatable_and_preserves_manual_session():
    from catan_engine.verification import run_suite

    app = SandboxApplication()
    session = app.new_session({"scenario_id": "production"})
    session.apply({"type": "RollDice", "red": 4, "yellow": 4, "event": "TRADE"}, 0)
    before = deepcopy(session.view())
    replay = deepcopy(session.replay())
    first = run_suite()
    second = run_suite()
    assert first == second
    assert first["ok"]
    assert first["summary"]["unsupported"] > 0
    assert session.view() == before
    assert session.replay() == replay
    assert list(app.sessions) == [session.id]
