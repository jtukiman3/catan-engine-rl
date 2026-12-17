from collections import Counter
from copy import deepcopy
import inspect
import json
import random

import pytest

from catan_engine import builder, jev_brief
from catan_engine.builder import BuildPolicy
from catan_engine.jev import JevPolicy, decision_state
from catan_engine.jev_brief import (EFFECTS, FEATURES, BriefJevPolicy, brief_choices, brief_options,
                                    brief_state)
from catan_engine.model import Building, BuildingKind, Resource
from catan_engine.rl import SeafarersEnv


class FakeTransport:
    """Deterministic chooser: a picker over criteria, default the first key."""

    def __init__(self, pick=None):
        self.bodies = []
        self.pick = pick or (lambda criteria: next(iter(criteria)))

    def __call__(self, body):
        self.bodies.append(deepcopy(body))
        criteria = body["questions"]["action"]["criteria"]
        choice = self.pick(criteria)
        return {"model": "jev-1.13.0", "answers": {"action": {
            "type": "choice", "choice": choice, "confidence": 0.5,
            "probabilities": {k: float(k == choice) for k in criteria}}},
            "usage": {"input_tokens": 1, "output_tokens": 0}}


def pick_label(prefix):
    def pick(criteria):
        return next((k for k, v in criteria.items() if isinstance(v, dict)
                     and v.get("label", "").startswith(prefix)), next(iter(criteria)))
    return pick


def played_env(steps=140, seed=3):
    """A Python-engine base game advanced by Builders; returns env and memory."""
    env = SeafarersEnv("base", 3, domestic_trade=False)
    env.reset(seed=seed)
    policies = [BuildPolicy(seed * 10 + i) for i in range(3)]
    for _ in range(steps):
        if env.actor is None:
            break
        obs = env.observe()
        env.step(env.actor, policies[env.actor].choose_action(obs))
    return env


def action_phase_env(hand):
    """Seat 0 in its action phase after setup, with an explicit hand."""
    env = played_env(steps=0)
    policies = [BuildPolicy(i) for i in range(3)]
    while env.game.phase.startswith("setup"):  # each step replaces env.game
        env.step(env.actor, policies[env.actor].choose_action(env.observe()))
    game = env.game
    game.phase, game.current_player, game.acting_players = "action", 0, [0]
    for r in Resource:
        game.bank[r] += game.players[0].resources[r]
        game.players[0].resources[r] = 0
    for name, n in hand.items():
        r = Resource[name]
        game.players[0].resources[r] = n
        game.bank[r] -= n
    return env


def test_state_keys_follow_the_single_registry_and_carry_no_values():
    obs = played_env().observe()
    state = brief_state(obs, Counter())
    top = list(dict.fromkeys(k.split(".", 1)[0] for k in FEATURES))
    assert list(state) == [k for k in top if k in state]
    assert set(state) <= set(top)
    for opponent in state["opponents"]:
        assert set(opponent) <= {k.split(".", 1)[1] for k in FEATURES if k.startswith("opponents.")}
    text = json.dumps(state)
    for banned in ("value", "score", "rank", "prefer", "recommend", "best_action"):
        assert banned not in text


def test_state_reports_hand_income_rates_and_seven_risk():
    env = action_phase_env({"ORE": 3, "GRAIN": 3, "WOOL": 3})
    state = brief_state(env.observe(0), Counter())
    assert state["hand"] == {"brick": 0, "lumber": 0, "wool": 3, "grain": 3, "ore": 3}
    assert state["hand_cards"] == 9 and state["cards_lost_if_seven_now"] == 4
    assert state["discard_if_over_cards"] == 7
    assert set(state["trade_rate"]) == {"brick", "lumber", "wool", "grain", "ore"}
    assert state["vp_incl_hidden"] == 2 and state["vp_target"] == 10
    assert len(state["opponents"]) == 2
    assert state["income_total_cards_per_roll"] == pytest.approx(
        sum(state["income_cards_per_roll"].values()), abs=0.02)


def test_one_option_per_template_in_order_then_macros():
    env = action_phase_env({"ORE": 2, "GRAIN": 2, "WOOL": 4, "BRICK": 1, "LUMBER": 1})
    obs = env.observe(0)
    choices = brief_choices(obs, Counter())
    templates = obs["action_templates"]
    assert [c.steps for c in choices[:len(templates)]] == [[t] for t in templates]
    macros = choices[len(templates):]
    assert macros, "a 4:1 wool trade funds a city"
    for macro in macros:
        assert len(macro.steps) >= 2
        assert all(s["type"] == "maritime_trade" for s in macro.steps[:-1])
        assert macro.steps[0] in templates
    city = next(m for m in macros if m.steps[-1]["type"] == "build_city")
    assert city.entry["label"].startswith("Bank trade 4 wool for 1 ore; then build city at")
    assert city.entry["effects"]["vp_change"] == 1
    assert len({json.dumps(c.entry, sort_keys=True) for c in choices}) == len(choices)


def test_option_effects_use_only_registered_names():
    env = action_phase_env({"ORE": 3, "GRAIN": 2, "WOOL": 4, "BRICK": 2, "LUMBER": 2})
    for entry in brief_options(env.observe(0), Counter()):
        assert set(entry) <= {"label", "effects"}
        assert set(entry["effects"]) <= set(EFFECTS)


def test_development_purchase_is_an_expectation_over_public_unseen_cards():
    env = action_phase_env({"ORE": 1, "GRAIN": 1, "WOOL": 1})
    env.game.players[0].development = ["KNIGHT", "VICTORY_POINT"]
    obs = env.observe(0)
    entry = next(c.entry for c in brief_choices(obs, Counter({"MONOPOLY": 1}))
                 if c.steps == [{"type": "buy_development"}])
    effects = entry["effects"]
    assert "expected" in entry["label"] and effects["expected"]
    unseen = Counter({"KNIGHT": 13, "VICTORY_POINT": 4, "ROAD_BUILDING": 2,
                      "YEAR_OF_PLENTY": 2, "MONOPOLY": 1})
    assert effects["draw_odds"] == {k.lower(): round(n / 22, 2) for k, n in unseen.items()}
    assert effects["vp_change"] == round(4 / 22, 2)
    assert effects["hand_after"] == {"brick": 0, "lumber": 0, "wool": 0, "grain": 0, "ore": 0}


def test_roads_say_what_they_lead_to_and_robber_moves_show_who_is_blocked():
    env = played_env(steps=40)
    obs = env.observe()
    labels = [c.entry["label"] for c in brief_choices(obs, Counter())]
    for label in labels:
        if label.startswith("Build road") or label.startswith("Place road"):
            assert "site" in label or "no new site" in label
    env = played_env(steps=0)
    policies = [BuildPolicy(i) for i in range(3)]
    while env.game.phase.startswith("setup"):
        env.step(env.actor, policies[env.actor].choose_action(env.observe()))
    game = env.game
    game.phase, game.current_player, game.acting_players = "move_token", 0, [0]
    obs = env.observe(0)
    if not any(a["type"] == "move_token" for a in obs["action_templates"]):
        pytest.skip("engine did not expose robber moves for this synthetic phase")
    entries = brief_options(obs, Counter())
    assert all(e["label"].startswith("Move robber to") for e in entries)
    assert any("opponent_income_change_per_roll" in e["effects"] for e in entries)


def test_brief_never_calls_builder_values_or_preferences(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Builder value/preference used by the brief")
    env = action_phase_env({"ORE": 2, "GRAIN": 2, "WOOL": 4, "BRICK": 2, "LUMBER": 2})
    for name in ("value", "choose_action", "_purchase_value", "_extra_plan", "_road_building_value"):
        monkeypatch.setattr(builder.BuildPolicy, name, forbidden, raising=False)
        monkeypatch.setattr(builder._PositionPolicy, name, forbidden, raising=False)
    obs = env.observe(0)
    brief_state(obs, Counter())
    brief_options(obs, Counter())
    source = inspect.getsource(jev_brief)
    assert "BuildPolicy" not in source and ".value(" not in source


def _swap_hidden_information(game, seat, rng):
    others = [p for p in game.players if p.id != seat]
    # Opponents' resource identities, each count fixed (the pool and bank too).
    pool = [r for p in others for r, n in p.resources.items() for _ in range(n)]
    rng.shuffle(pool)
    for p in others:
        count = sum(p.resources.values())
        mine, pool = pool[:count], pool[count:]
        p.resources = {r: mine.count(r) for r in Resource}
    # Opponents' unrevealed development cards and the deck order.
    hidden = [c for p in others for c in p.development + p.new_development] + game.development_deck
    rng.shuffle(hidden)
    for p in others:
        n, m = len(p.development), len(p.new_development)
        p.development, p.new_development, hidden = hidden[:n], hidden[n:n + m], hidden[n + m:]
    game.development_deck = hidden
    game.rng = random.Random(rng.random())


@pytest.mark.parametrize("steps", [60, 140, 220])
def test_brief_is_byte_identical_under_hidden_information_swaps(steps):
    env = played_env(steps=steps, seed=11)
    if env.actor is None:
        pytest.skip("game ended")
    seat = env.actor
    memory = Counter({"MONOPOLY": 1})

    def render(environment):
        obs = environment.observe(seat)
        transport = FakeTransport()
        policy = BriefJevPolicy(transport)
        policy.known_development_plays.update(memory)
        policy.choose_action(obs)
        return json.dumps([brief_state(obs, memory), brief_options(obs, memory),
                           transport.bodies], sort_keys=True)

    before = render(env)
    for trial in range(3):
        _swap_hidden_information(env.game, seat, random.Random(trial))
        assert render(env) == before


def test_poisoned_private_fields_never_reach_the_request():
    env = action_phase_env({"ORE": 3, "GRAIN": 2, "WOOL": 1})
    obs = env.observe(0)
    obs["view"]["players"][1]["resources"] = {"secret": 12345}
    obs["view"]["players"][2]["development_cards"] = ["secret-deck"]
    obs["view"]["development_deck"] = ["secret-order"]
    transport = FakeTransport()
    BriefJevPolicy(transport).choose_action(obs)
    assert "secret" not in json.dumps(transport.bodies)


def test_macro_completes_without_new_requests_and_records_completion():
    env = action_phase_env({"ORE": 2, "GRAIN": 2, "WOOL": 8})
    transport = FakeTransport(pick_label("Bank trade 4 wool for 1 ore; then build city"))
    policy = BriefJevPolicy(transport)
    first = policy.choose_action(env.observe(0))
    assert first == {"type": "maritime_trade", "give": "WOOL", "get": "ORE", "ratio": 4}
    env.step(0, first)
    second = policy.choose_action(env.observe(0))
    assert second["type"] == "build_city"
    env.step(0, second)
    assert policy.request_count == len(transport.bodies) == 1
    assert policy.local_steps == 1
    assert policy.macros[-1]["status"] == "completed"
    assert env.game.board.buildings[second["vertex"]].kind is BuildingKind.CITY


def test_macro_aborts_cleanly_when_next_step_is_no_longer_legal():
    env = action_phase_env({"ORE": 1, "GRAIN": 2, "WOOL": 8})
    transport = FakeTransport(pick_label("Bank trade 4 wool for 1 ore; Bank trade 4 wool for 1 ore; then build city"))
    policy = BriefJevPolicy(transport)
    first = policy.choose_action(env.observe(0))
    assert first["type"] == "maritime_trade" and policy.commitment
    env.step(0, first)
    # Another rule change (here a test hand edit) removes the planned trade
    # but leaves a real choice (a card purchase), so a new request is needed.
    env.game.players[0].resources[Resource.WOOL] = 3
    action = policy.choose_action(env.observe(0))
    assert action in env.observe(0)["action_templates"]
    assert policy.request_count == 2
    assert policy.macros[-1]["status"] == "aborted"
    assert policy.commitment is None


def test_commitment_never_crosses_turns():
    env = action_phase_env({"ORE": 1, "GRAIN": 2, "WOOL": 8})
    policy = BriefJevPolicy(FakeTransport(pick_label("Bank trade 4 wool for 1 ore; Bank trade")))
    policy.choose_action(env.observe(0))
    obs = env.observe(0)
    obs["view"]["turn"] += 3
    policy.choose_action(obs)
    assert policy.macros[0]["status"] == "aborted"
    assert policy.request_count == 2


def test_discard_cards_are_chosen_with_the_brief_state():
    env = action_phase_env({"ORE": 5, "GRAIN": 4})
    obs = env.observe(0)
    obs["view"]["phase"] = "discard"
    obs["action_templates"] = [{"type": "discard", "count": 4}]
    transport = FakeTransport()
    action = BriefJevPolicy(transport).choose_action(obs)
    assert sum(action["resources"].values()) == 4
    assert transport.bodies and all("hand_cards" in body["state"] and "hexes" not in body["state"]
                                    for body in transport.bodies)


def test_forced_action_needs_no_request_and_counter_is_exposed():
    env = played_env(steps=0)
    obs = env.observe()
    obs["action_templates"] = [{"type": "roll"}]
    transport = FakeTransport()
    policy = BriefJevPolicy(transport)
    assert policy.choose_action(obs) == {"type": "roll"}
    assert policy.request_count == 0 and not transport.bodies


def test_raw_state_mode_sends_decision_state_with_brief_options():
    env = action_phase_env({"ORE": 2, "GRAIN": 2, "WOOL": 4})
    obs = env.observe(0)
    transport = FakeTransport()
    BriefJevPolicy(transport, state_mode="raw").choose_action(obs)
    body = transport.bodies[0]
    assert body["state"] == {**decision_state(obs), "recent_own_actions": []}
    assert list(body["questions"]["action"]["criteria"].values()) == brief_options(obs, Counter())


def test_expansions_and_domestic_trade_are_explicitly_unsupported():
    with pytest.raises(NotImplementedError):
        brief_state(SeafarersEnv("new-shores", 3).observe(), Counter())
    env = action_phase_env({"ORE": 1})
    obs = env.observe(0)
    obs["action_templates"].append({"type": "propose_trade", "to": 1})
    with pytest.raises(NotImplementedError):
        brief_options(obs, Counter())


def test_request_is_much_smaller_than_the_raw_request():
    env = played_env(steps=150, seed=5)
    while env.actor is not None and len(env.observe()["action_templates"]) < 3:
        env.step(env.actor, BuildPolicy(1).choose_action(env.observe()))
    obs = env.observe()
    raw, brief = FakeTransport(), FakeTransport()
    JevPolicy(raw).choose_action(obs)
    BriefJevPolicy(brief).choose_action(obs)
    size = lambda body: len(json.dumps(body).encode())
    assert size(brief.bodies[0]) < size(raw.bodies[0]) / 2


def test_full_three_player_game_against_builders_with_fake_jev():
    pytest.importorskip("catan_engine._catan_native")
    from catan_engine.rust_backend import RustSeafarersEnv

    def max_vp(criteria):
        def vp(item):
            value = item[1]
            return value.get("effects", {}).get("vp_change", 0) if isinstance(value, dict) else 0
        return max(criteria.items(), key=vp)[0]

    env = RustSeafarersEnv("base", 3, domestic_trade=False)
    env.reset(seed=7)
    transport = FakeTransport(max_vp)
    jev = BriefJevPolicy(transport, max_requests=2000)
    seats = {0: jev, 1: BuildPolicy(1), 2: BuildPolicy(2)}
    steps = 0
    while env.actor is not None and steps < 3000:
        obs = env.observe()
        action = seats[env.actor].choose_action(obs)
        env.step(env.actor, action)
        steps += 1
    assert env.terminated
    assert jev.request_count == len(transport.bodies) > 0
    assert all(m["status"] in ("completed", "aborted") for m in jev.macros)


# ---------------------------------------------------------------- paid-runner safety (offline)

def _runner():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
    import experiment_jev_brief
    return experiment_jev_brief


def test_budgeted_transport_refuses_before_sending_over_either_cap():
    X = _runner()
    sent = []

    def inner(body):
        sent.append(body)
        return {"usage": {"input_tokens": 10}}
    body = {"state": "x" * 1000}
    capped = X.BudgetedTransport(inner, max_requests=1, max_usd=1.0)
    capped(body)
    with pytest.raises(X.JevError, match="request cap"):
        capped(body)
    poor = X.BudgetedTransport(inner, max_requests=10, max_usd=X.usd(500))
    with pytest.raises(X.JevError, match="dollar cap"):
        poor(body)
    assert len(sent) == 1


def test_runner_requires_key_and_caps_for_paid_runs_and_never_reads_a_key_when_dry(tmp_path, monkeypatch):
    X = _runner()
    with pytest.raises(SystemExit):
        X.main(["positions", "--output", str(tmp_path / "a"), "--max-requests", "3", "--max-usd", "1"])
    with pytest.raises(SystemExit):
        X.main(["positions", "--output", str(tmp_path / "a"), "--max-requests", "3",
                "--key-file", str(tmp_path / "missing-key")])
    with pytest.raises(SystemExit):
        X.main(["games", "--output", str(tmp_path / "a"), "--dry-run"])
    monkeypatch.setattr(X, "HttpTransport", lambda *a, **k: pytest.fail("dry run built a live transport"))
    assert X.main(["positions", "--output", str(tmp_path / "b"), "--no-prior", "--fresh", "1",
                   "--repeats", "1", "--max-requests", "3", "--dry-run"]) == 0
    assert len(list((tmp_path / "b" / "receipts").glob("*.json"))) == 3


def test_runner_resumes_without_requests_and_blocks_interrupted_sessions(tmp_path):
    X = _runner()
    out = tmp_path / "run"
    args = ["positions", "--output", str(out), "--no-prior", "--fresh", "1", "--repeats", "1",
            "--max-requests", "4", "--dry-run"]
    X.main(args)
    assert X.journal_spending(out / "sessions")[0] == 3
    X.main(args + ["--resume"])
    assert X.journal_spending(out / "sessions")[0] == 3  # no new request
    next((out / "receipts").glob("*.json")).unlink()
    with pytest.raises(SystemExit, match="interrupted attempt"):
        X.main(args + ["--resume"])
    with pytest.raises(SystemExit, match="configuration differs"):
        X.main(args[:-3] + ["--max-requests", "4", "--repeats", "2", "--dry-run", "--resume"])


def test_stale_commitment_is_dropped_when_a_new_game_starts():
    env = action_phase_env({"ORE": 1, "GRAIN": 2, "WOOL": 8})
    policy = BriefJevPolicy(FakeTransport(pick_label("Bank trade 4 wool for 1 ore; Bank trade")))
    policy.choose_action(env.observe(0))
    assert policy.commitment
    fresh = SeafarersEnv("base", 3, domestic_trade=False)
    fresh.reset(seed=1)
    policy.choose_action(fresh.observe())
    assert policy.macros[0]["status"] == "aborted" and policy.macros[0]["reason"] == "new game"


def test_games_mode_never_starts_a_game_the_remaining_budget_cannot_finish(tmp_path):
    X = _runner()
    with pytest.raises(SystemExit, match="cannot cover"):
        X.main(["games", "--output", str(tmp_path / "g"), "--boards", "1", "--max-requests", "50",
                "--max-requests-per-game", "60", "--dry-run"])
    assert not (tmp_path / "g" / "sessions").exists()


def test_can_pay_now_is_exact_where_rounds_to_afford_is_approximate():
    # One ore short of a city; surplus 2 brick + 2 grain cannot make a whole 4:1 trade.
    env = action_phase_env({"BRICK": 2, "GRAIN": 4, "ORE": 2})
    state = brief_state(env.observe(0), Counter())
    if min(state["trade_rate"].values()) < 4:
        pytest.skip("seat has a port in this layout")
    assert state["rounds_to_afford"]["city"] == 0
    assert "city" not in state["can_pay_now"] and "road" in state["can_pay_now"]


def test_state_has_margins_turn_order_and_flags_dead_builds_without_a_sentinel():
    env = action_phase_env({"ORE": 3, "GRAIN": 2})
    for p in env.game.players:
        p.played_knights = 0
    state = brief_state(env.observe(0), Counter())
    assert state["vp_margin"] == state["vp_incl_hidden"] - max(o["visible_vp"] for o in state["opponents"])
    assert state["income_margin_cards_per_roll"] == pytest.approx(
        state["income_total_cards_per_roll"] - max(o["income_total_cards_per_roll"] for o in state["opponents"]),
        abs=0.011)
    assert state["turn_order_position"] == 0
    assert [o["acts_after_you"] for o in state["opponents"]] == [1, 2]
    env.game.development_deck = []
    state = brief_state(env.observe(0), Counter())
    assert "dev_card" in state["cannot_build"] and state["rounds_to_afford"]["dev_card"] is None
    assert 50 not in [v for k, v in state["rounds_to_afford"].items() if k in state["cannot_build"]]


def test_runner_rejects_non_finite_dollar_caps(tmp_path):
    X = _runner()
    for cap in ("nan", "inf", "-1"):
        with pytest.raises(SystemExit):
            X.main(["positions", "--output", str(tmp_path / cap), "--max-requests", "3", "--max-usd", cap,
                    "--key-file", str(tmp_path / "missing-key")])
        assert not (tmp_path / cap).exists()


def test_partial_case_preparation_is_never_reused_as_complete(tmp_path):
    X = _runner()
    args = ["positions", "--output", str(tmp_path / "p"), "--no-prior", "--fresh", "1", "--repeats", "1",
            "--max-requests", "3", "--dry-run"]
    X.main(args)
    manifest = json.loads((tmp_path / "p" / "cases.json").read_text())
    assert len(manifest["cases"]) == 1
    case = next((tmp_path / "p" / "cases").glob("*.json"))
    case.write_text(case.read_text().replace('"split"', '"Split"'))
    with pytest.raises(SystemExit, match="missing or changed"):
        X.main(args + ["--resume"])
