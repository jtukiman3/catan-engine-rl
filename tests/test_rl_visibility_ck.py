from copy import deepcopy
import json

import pytest

from catan_engine.benchmark import check_invariants, run_episode
from catan_engine.dataset import transitions
from catan_engine.jev import JevPolicy, decision_state
from catan_engine.model import Building, BuildingKind, Commodity, Resource
from catan_engine.recording import open_journal, recover_replay
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.visibility import filter_event
from test_cities_knights_progress import PLAYABLE_PROGRESS, _progress_game
from test_jev import FakeTransport


def fund(env, player, material, count):
    bank = env.game.bank if isinstance(material, Resource) else env.game.commodity_bank
    hand = env.game.players[player].resources if isinstance(material, Resource) else env.game.players[player].commodities
    bank[material] -= count
    hand[material] += count


def action_phase(env, player=0):
    env.game.phase = "action"
    env.game.current_player = player
    env.game.acting_players = [player]


@pytest.mark.parametrize("scenario", ["base", "new-shores", "fog-islands"])
def test_ck_seeded_rollouts_replay_and_include_expansion_state(scenario):
    env = SeafarersEnv(scenario, 3, 180, cities_knights=True)
    env.reset(seed=31)
    policies = [RandomPolicy(i, favor_building=True) for i in range(3)]
    for _ in range(180):
        if env.actor is None:
            break
        observation = env.observe()
        env.step(env.actor, policies[env.actor].choose_action(observation))
        check_invariants(env)
    replayed = SeafarersEnv.replay(env.replay_record())
    assert replayed.cities_knights and replayed.fingerprint() == env.fingerprint()
    assert replayed.history == env.history
    state = decision_state(env.observe())
    assert {"knights", "barbarian", "commodity_bank", "progress_decks", "expansions"} <= state.keys()
    assert "cities_knights" in state["expansions"]
    full = env.research_state()["game"]
    assert "rng" in full and "progress_decks" in full and "fog_truth" in full
    assert "rng" not in json.dumps(state) and "fog_truth" not in json.dumps(state)


@pytest.mark.parametrize("policy_type", ["random", "jev"])
def test_ck_discards_allow_commodities_and_reject_invalid_quantities_atomically(policy_type):
    env = SeafarersEnv("base", cities_knights=True)
    fund(env, 0, Commodity.COIN, 10)
    env.game.phase, env.game.acting_players, env.game.pending_discards = "discard", [0], {0}
    obs = env.observe()
    assert obs["parameters"]["discard"]["maximum"]["COIN"] == 10
    policy = RandomPolicy(1) if policy_type == "random" else JevPolicy(FakeTransport())
    action = policy.choose_action(obs)
    assert action["resources"] == {"COIN": 5}
    before = env.fingerprint()
    with pytest.raises(Exception):
        env.step(0, {**action, "resources": {"COIN": 11}})
    assert env.fingerprint() == before and not env.history
    env.step(0, action)
    check_invariants(env)


@pytest.mark.parametrize("card", PLAYABLE_PROGRESS)
def test_every_ck_progress_card_passes_rl_and_jev_boundary(card):
    env = SeafarersEnv("base", cities_knights=True)
    env.game = _progress_game(card)
    observation = env.observe()
    action = next(a for a in observation["action_templates"]
                  if a.get("type") == "play_progress" and a.get("card") == card)
    # Force this card to test both the policy path and engine execution.
    observation["action_templates"] = [action]
    policy = JevPolicy(FakeTransport())
    env.step(0, policy.choose_action(observation))
    for _ in range(4):
        if env.game.phase != "progress_choice":
            break
        observation = env.observe()
        action = policy.choose_action(observation)
        env.step(env.actor, action)


def test_production_is_visible_by_resource_and_ck_commodity():
    env = SeafarersEnv("base", cities_knights=True)
    tile = next(h for h in env.game.board.hexes.values() if h.terrain.name == "FOREST")
    env.game.board.buildings[tile.vertices[0]] = Building(1, BuildingKind.CITY)
    env.game.phase, env.game.current_player, env.game.acting_players = "roll", 0, [0]
    # Alchemist makes production deterministic while leaving the event die engine-owned.
    env.game.players[0].progress_cards = ["ALCHEMIST"]
    dice = next([a, b] for a in range(1, 7) for b in range(1, 7) if a + b == tile.number)
    env.step(0, {"type": "play_progress", "card": "ALCHEMIST", "dice": dice})
    event = env.observe(2)["view"]["visible_events"][-1]
    gain = next(x for x in event["material_changes"] if x["player"] == 1)
    assert gain["materials"] == {"LUMBER": 1, "PAPER": 1}
    assert gain["identity_visible"]


def test_robber_keeps_identity_for_participants_and_count_for_bystanders():
    env = SeafarersEnv("base")
    fund(env, 1, Resource.ORE, 2)
    env.game.phase, env.game.acting_players, env.game.pending_victims = "steal", [0], [1]
    result = env.step(0, {"type": "steal", "victim": 1})
    assert "facts" not in result and "research_state" not in result
    assert env.research_event() == env.history[-1]
    event = env.history[-1]
    assert all("materials" in change for change in filter_event(event, 0)["material_changes"])
    assert all("materials" in change for change in filter_event(event, 1)["material_changes"])
    assert all("materials" not in change for change in filter_event(event, 2)["material_changes"])
    assert sum(abs(x["count_delta"]) for x in filter_event(event, 2)["material_changes"]) == 2
    assert "ORE" in json.dumps(event)


@pytest.mark.parametrize("card", ["WEDDING", "MASTER_MERCHANT", "SPY"])
def test_private_progress_choices_hide_selected_identities_from_bystanders(card):
    env = SeafarersEnv("base", cities_knights=True)
    env.game = _progress_game(card)
    action = next(a for a in env.observe()["action_templates"] if a.get("card") == card)
    env.step(0, action)
    actor = env.actor
    target = env.game.pending_progress_choice["queue"][0]
    outsider = next(i for i in range(3) if i not in {0, target})
    observation = env.observe()
    if card == "MASTER_MERCHANT":
        assert observation["view"]["progress_choice"]["cards"]["ORE"] == 2
        assert "progress_choice" not in env.observe(outsider)["view"]
    env.step(actor, JevPolicy(FakeTransport()).choose_action(observation))
    visible = filter_event(env.history[-1], outsider)
    assert "cards" not in visible["action"] and "card" not in visible["action"]
    assert all("materials" not in change for change in visible["material_changes"])
    assert all("gained" not in change and "lost" not in change for change in visible["card_changes"])


def test_open_trade_history_and_private_commercial_harbor_are_distinct():
    env = SeafarersEnv("base", cities_knights=True)
    action_phase(env)
    fund(env, 0, Resource.BRICK, 2)
    fund(env, 1, Commodity.COIN, 2)
    env.step(0, {"type": "propose_trade", "to": 1, "give": {"BRICK": 1}, "receive": {"COIN": 1}})
    env.step(1, {"type": "accept_trade", "id": env.game.pending_trade["id"]})
    assert all(x["identity_visible"] for x in filter_event(env.history[-1], 2)["material_changes"])
    env.game.commercial_harbor_targets = {1}
    env.step(0, {"type": "commercial_harbor_offer", "player": 1, "resource": "BRICK"})
    assert "resource" not in filter_event(env.history[-1], 2)["action"]
    assert env.observe()["view"]["progress_choice"]["offered"] == "BRICK"
    env.step(1, {"type": "progress_choice", "commodity": "COIN"})
    assert "commodity" not in filter_event(env.history[-1], 2)["action"]
    assert all(not x["identity_visible"] for x in filter_event(env.history[-1], 2)["material_changes"])


def test_ck_journal_and_training_export_keep_raw_and_filtered_layers(tmp_path):
    root = tmp_path / "session"
    summary, replay = run_episode("fog-islands", 3, 31, 20, [RandomPolicy] * 3,
                                  session_dir=root, cities_knights=True)
    assert summary["error"] is None and summary["cities_knights"]
    assert recover_replay(root) == replay
    player_rows = list(transitions(root))
    raw_rows = list(transitions(root, visibility="omniscient"))
    assert len(player_rows) == len(raw_rows) == 20
    for player, raw in zip(player_rows, raw_rows):
        assert "research_state" not in player and "factory_seed" not in player["policy"]
        assert player["next_observation"]["view"]["you"]["id"] == player["player"]
        assert player["observation"]["action_templates"]
        assert player["behavior_action_probability"] is None
        assert "fog_truth" not in json.dumps(player)
        assert "fog_truth" in raw["research_state"]["game"]
        assert "resources" in raw["research_state"]["game"]["players"][1]
        assert raw["next_research_state"]["step"] == raw["step"] + 1
    # Recovery rejects a valid but changed journal fingerprint, rather than
    # silently endorsing a replay produced by incompatible rules.
    lines = journal_text(root).splitlines()
    event = json.loads(lines[-1]); event["fingerprint"] = "wrong"
    lines[-1] = json.dumps(event)
    (root / "events.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="fingerprint"):
        recover_replay(root)


def test_truncated_rl_row_keeps_bootstrap_state_and_next_action_mask(tmp_path):
    root = tmp_path / "session"
    run_episode("base", 3, 0, 1, [RandomPolicy] * 3, session_dir=root, cities_knights=True)
    row = next(transitions(root))
    assert row["truncated"] and not row["terminated"] and row["bootstrap_allowed"]
    assert row["next_actor"] == row["player"] == 0
    assert row["next_observation"]["action_templates"]
    assert row["next_observation"]["scheduled_actor"] == 0


def journal_text(directory):
    with open_journal(directory) as stream:
        return stream.read()
