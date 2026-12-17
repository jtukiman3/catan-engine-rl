"""port_gain feature, the optional Builder port weight, and the port_synergy analysis."""
import json
from pathlib import Path
import sys

import pytest

from catan_engine import experiments as ex
from catan_engine import headless
from catan_engine import sequence_rows as sr
from catan_engine.builder import BuildPolicy
from catan_engine.builder_features import Position
from catan_engine.builder_params import (BUNDLED, DEFAULT_WEIGHTS, WEIGHTS_DIR, ParamBuildPolicy, load_weights,
                                         parse_weights, port_aware)
from catan_engine.model import Building, BuildingKind

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import port_synergy  # noqa: E402


def setup_position(seed=3, board_seed=5):
    env = headless.make_env("base", 4, board_seed=board_seed)
    return Position.from_observation(env.reset(seed=seed))


def with_settlement(position, vertex, port_resource="keep"):
    """Seat 0 owns one settlement at ``vertex``; optionally rewrite the port touching it."""
    result = position.clone()
    result._cache = {}
    result.board.buildings = {vertex: Building(0, BuildingKind.SETTLEMENT)}
    if port_resource != "keep":
        ports = [dict(p, ratio=3 if port_resource is None else 2, resource=port_resource)
                 if vertex in p["vertices"] else p for p in position.layout["ports"]]
        result.layout = {**position.layout, "ports": ports}
    return result


def port_vertex(position):
    """A port vertex touching at least one producing hex."""
    for port in position.layout["ports"]:
        for vertex in port["vertices"]:
            income = with_settlement(position, vertex).production()[0]
            if sum(income.values()) > 0:
                return vertex, income
    raise AssertionError("no producing port vertex")


def test_port_gain_is_appended_last_and_keeps_every_other_key():
    f = setup_position().feature_values()
    assert list(f) == [*sr.SNAPSHOT_FEATURES, "port_gain"]
    assert f["port_gain"] == 0.0  # nobody owns anything yet


def test_two_to_one_port_counts_only_matching_income():
    base = setup_position()
    vertex, income = port_vertex(base)
    produced = next(r for r, v in income.items() if v > 0)
    missing = next(r for r, v in income.items() if v == 0)
    matching = with_settlement(base, vertex, produced.lower()).feature_values()
    assert matching["port_gain"] == pytest.approx(income[produced] * (1 / 2 - 1 / 4))
    assert matching["port_gain"] > 0 and matching[f"port_{produced.lower()}"] == 2
    unmatched = with_settlement(base, vertex, missing.lower()).feature_values()
    assert unmatched["port_gain"] == 0.0 and unmatched[f"port_{missing.lower()}"] == 2
    generic = with_settlement(base, vertex, None).feature_values()
    assert generic["port_gain"] == pytest.approx(sum(income.values()) / 12)
    # Same units as income_total: cards per roll.
    assert generic["income_total"] == pytest.approx(sum(income.values()))
    # No port at all: zero gain. Pick a land vertex away from every port.
    port_vertices = {v for p in base.layout["ports"] for v in p["vertices"]}
    inland = next(v for h in base.board.hexes.values() if h.number for v in h.vertices if v not in port_vertices)
    assert with_settlement(base, inland).feature_values()["port_gain"] == 0.0


def test_weights_files_without_port_still_load_and_port_is_optional():
    for name in BUNDLED.values():
        data = load_weights(WEIGHTS_DIR / name)
        assert data["early"]["port"] == 0.0 and (data["late"] is None or data["late"]["port"] == 0.0)
    doc = {"format": "builder-weights-v1", "weights": {**DEFAULT_WEIGHTS, "port": 3}}
    assert parse_weights(doc)["early"]["port"] == 3.0
    for bad in ({**DEFAULT_WEIGHTS, "port": -1}, {**DEFAULT_WEIGHTS, "ports": 1},
                {k: v for k, v in DEFAULT_WEIGHTS.items() if k != "income"} | {"port": 1}):
        with pytest.raises(ValueError):
            parse_weights({"format": "builder-weights-v1", "weights": bad})


def test_zero_port_weight_is_bit_identical_and_port_aware_adds_the_term():
    base = setup_position()
    vertex, income = port_vertex(base)
    produced = next(r for r, v in income.items() if v > 0)
    position = with_settlement(base, vertex, produced.lower())
    reference = BuildPolicy(1).value(position)
    assert ParamBuildPolicy(1).value(position) == reference
    assert ParamBuildPolicy(1, {**DEFAULT_WEIGHTS, "port": 0}).value(position) == reference
    gain = position.feature_values()["port_gain"]
    assert gain > 0
    assert port_aware(1).value(position) == pytest.approx(reference + DEFAULT_WEIGHTS["income"] * gain)
    assert port_aware(1).early["port"] == DEFAULT_WEIGHTS["income"] == 8.0


@pytest.mark.parametrize("factory", ["catan_engine.builder_params:tuned_fixed",
                                     "catan_engine.builder_params:default_params"])
def test_existing_policies_play_as_before(factory):
    # tuned_fixed from the shipped file vs. the same weights given inline with port=0.
    def comparable(row):
        return {k: v for k, v in row.items() if k not in ("seconds", "stats_seconds", "seats", "winner_policy")}
    games = [headless.play_game(7, [factory] + ["builder"] * 2, rotation=1, players=3, board_seed=303,
                                keep_replay=True, stats=False) for _ in range(2)]
    assert games[0]["outcome"] == "completed" and comparable(games[0]) == comparable(games[1])
    if factory.endswith("default_params"):
        reference = headless.play_game(7, ["builder"] * 3, rotation=1, players=3, board_seed=303,
                                       keep_replay=True, stats=False)
        assert comparable(games[0]) == comparable(reference)


def spec(name="port-synergy-test"):
    return {"name": name, "question": "smoke", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                      "domestic_trade": False, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": 2, "seed": 20261017}, "dice_per_board": 1,
            "lineup": ["catan_engine.builder_params:port_aware", "builder", "builder"],
            "seating": "all_rotations", "backend": "python", "workers": None,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ex.HOME_ENV, str(tmp_path_factory.mktemp("home")))
        directory = tmp_path_factory.mktemp("exp") / "port-synergy-test"
        ex.run(spec(), directory, workers=3)
    return directory


def test_port_synergy_on_a_smoke_run(experiment, tmp_path):
    document = port_synergy.run(experiment, tmp_path, workers=2, draws=20)
    rows = document["rows"]
    games = [r for r in ex._read_rows(experiment) if r["outcome"] == "completed"]
    assert len(rows) == 3 * len(games) and document["skipped"] == {}
    by_game = {}
    for r in rows:
        by_game.setdefault(r["task_id"], []).append(r)
        assert r["setup_port_gain"] == pytest.approx(port_synergy.port_gain(r["setup_income"], r["setup_ports"]))
        assert r["setup_income_pips"] == pytest.approx(36 * sum(r["setup_income"].values()), abs=1e-2)
    assert all(sum(r["win"] for r in seats) == 1 for seats in by_game.values())
    assert {r["policy"] for r in rows} == {"catan_engine.builder_params:port_aware", "builder"}
    summary = json.loads((tmp_path / "port_synergy.json").read_text())["summary"]
    assert summary["player_games"] == len(rows)
    assert "port_gain" in summary["regression"]["coefficients"]
    assert "Port synergy" in (tmp_path / "port_synergy.md").read_text()


def test_setup_port_gain_matches_the_builder_feature(experiment):
    row = next(r for r in ex._read_rows(experiment) if r["outcome"] == "completed")
    record = json.loads(__import__("gzip").open(experiment / row["replay_file"], "rt").read())
    env = headless.make_env("base", 3, domestic_trade=False, board_seed=record["board_seed"])
    env.reset(seed=record["seed"])
    for decision in record["decisions"]:
        if not env.game.phase.startswith("setup"):
            break
        env.step(decision["player"], decision["action"])
    rows = port_synergy.analyze_game((str(experiment), row))["rows"]
    for seat in range(3):
        feature = Position.from_observation(env.observe(seat)).feature_values()["port_gain"]
        assert rows[seat]["setup_port_gain"] == pytest.approx(feature)
