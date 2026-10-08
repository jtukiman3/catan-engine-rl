"""Behavior parity against the real playable Python engine, not a toy kernel."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("catan_engine._catan_native", reason="optional Rust build; run scripts/build_native.py")

from catan_engine.engine import IllegalAction
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.rust_backend import RustSeafarersEnv


def differences(a, b, path="", unordered=()):
    # Key order counts: Python policies iterate observation dicts (the Builder
    # sums hex production in layout order), so a reordered view can change
    # floating-point ties and decisions while every value still matches.
    # ``unordered`` names keys compared as sets: Python's ``routes`` order is
    # perturbed by ship-move/Diplomat legality probes, which the native engine
    # does not imitate (Seafarers and Cities & Knights only).
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        same = a.keys() == b.keys() if path.rsplit("/", 1)[-1] in unordered else list(a) == list(b)
        if not same: return [(path, list(a), list(b))]
        return [d for k in a for d in differences(a[k], b[k], f"{path}/{k}", unordered)]
    if isinstance(a, list):
        if len(a) != len(b): return [(path, len(a), len(b))]
        return [d for i, (x,y) in enumerate(zip(a,b)) for d in differences(x,y,f"{path}/{i}", unordered)]
    return [] if a == b else [(path,a,b)]


@pytest.mark.parametrize("players,turn_rule,seed", [(3,"paired",1),(4,"paired",7),(5,"paired",3),
                                                   (6,"paired",4),(5,"classic",5),(6,"classic",6)])
def test_complete_matches_match_observations_actions_rewards_and_private_history(players, turn_rule, seed):
    py = SeafarersEnv("base", players, 5000, turn_rule=turn_rule, fast=True)
    rs = RustSeafarersEnv("base", players, 5000, turn_rule=turn_rule)
    a, b = py.reset(seed=seed), rs.reset(seed=seed)
    policies = [RandomPolicy(seed*1009+p, favor_building=True) for p in range(players)]
    assert not differences(a,b)
    while py.actor is not None:
        actor = py.actor
        action = policies[actor].choose_action(a)
        expected = py.step(actor,action)
        actual = rs.step(actor,action)
        assert not differences(expected,actual), (seed,py.steps,action,differences(expected,actual)[:4])
        a = expected["observation"]
        if py.steps % 250 == 0 or py.terminated:
            for viewer in range(players):
                assert not differences(py.observe(viewer),rs.observe(viewer))
    assert py.terminated, f"fixture seed {seed} did not complete"
    assert rs.terminated and rs.game.winner == py.game.winner
    replay = rs.replay_record()
    assert RustSeafarersEnv.replay(replay).fingerprint() == rs.fingerprint()


def test_rejected_parameter_choices_do_not_change_native_state_randomness_history_or_replay():
    env = RustSeafarersEnv(max_steps=100)
    while env.game.phase.startswith("setup_"):
        env.step(env.actor,env.observe()["action_templates"][0])
    before = env.fingerprint(), deepcopy(env.history), deepcopy(env.trace)
    for action in ({"type":"roll","extra":True}, {"type":"maritime_trade","give":"ORE","get":"WOOL","count":True},
                   {"type":"build_route","edge":"missing","kind":"ROAD"}, {"type":"end_turn"}):
        with pytest.raises(IllegalAction): env.step(env.actor,action)
        assert (env.fingerprint(),env.history,env.trace) == before
    env.step(env.actor,{"type":"roll"})
    clone = RustSeafarersEnv.replay(env.replay_record())
    assert env.observe() == clone.observe()


@pytest.mark.parametrize("kwargs", [{"scenario":"missing"},{"cities_knights":1},
                                  {"players":2},{"players":True},{"max_steps":False},
                                  {"turn_rule":"classic","players":4},{"domestic_trade":1},
                                  {"target_score":True}])
def test_unsupported_or_invalid_configuration_is_explicit(kwargs):
    with pytest.raises(ValueError): RustSeafarersEnv(**kwargs)


def test_truncation_bootstrapping_and_rewards():
    env = RustSeafarersEnv(max_steps=1)
    actor = env.actor
    result = env.step(actor,env.observe()["action_templates"][0])
    assert result["truncated"] and not result["terminated"]
    assert result["observation"]["actor"] is None
    assert result["observation"]["scheduled_actor"] == actor
    assert result["observation"]["action_templates"]
    assert set(result["rewards"].values()) == {0.0}
    with pytest.raises(IllegalAction): env.step(actor,{"type":"roll"})


def test_native_replay_identifies_backend_and_detects_tampering():
    env = RustSeafarersEnv(max_steps=3, target_score=8, domestic_trade=False,
                          random_desert=True, random_start=True, friendly_robber=True)
    replay = env.replay_record()
    replay["fingerprint"] = "tampered"
    with pytest.raises(ValueError,match="diverged"): RustSeafarersEnv.replay(replay)
    replay.pop("engine")
    with pytest.raises(ValueError,match="schema or engine"): RustSeafarersEnv.replay(replay)


def test_random_options_follow_python_seed_and_choices():
    from catan_engine.seafarers import SeafarersGame
    from catan_engine.rust_backend import RustGame
    for seed in (0,1,9,2**80):
        py = SeafarersGame("base",4,seed=seed,random_start=True,random_desert=True,friendly_robber=True)
        rs = RustGame(py)
        for _ in range(100):
            actor = min(py.acting_players)
            assert py.view(actor) == rs.view(actor)
            actions=sorted(py._legal_actions(actor),key=lambda a:json.dumps(a,sort_keys=True))
            # All-resource parameterizations are exercised by the match fixtures.
            executable=[a for a in actions if a["type"] not in {"propose_trade","discard"}]
            if not executable: break
            action=executable[0]
            py.act(actor,deepcopy(action));rs.act(actor,action)


def test_import_rejects_malformed_rng_and_unsafe_board_indices():
    from catan_engine._catan_native import NativeGame
    from catan_engine.rust_backend import _initial_state
    from catan_engine.seafarers import SeafarersGame
    state = _initial_state(SeafarersGame("base",3,seed=1))
    state["rng"]["words"] = []
    with pytest.raises(ValueError,match="random state"): NativeGame(json.dumps(state))
    state = _initial_state(SeafarersGame("base",3,seed=1))
    state["board"]["edges"][0]["a"] = 999
    with pytest.raises(ValueError,match="edge"): NativeGame(json.dumps(state))


@pytest.mark.parametrize("mutation", [
    lambda s:s.update(setup_order=[99]*6),
    lambda s:s.update(setup_index=7),
    lambda s:s.update(last_roll=[0,6]),
    lambda s:s.update(longest_owner=99),
    lambda s:s["players"][0].update(fleet=8),
    lambda s:s["sea"].update(gold_actors=[99]),
    lambda s:s["ck"].update(knight_order=[999]),
    lambda s:s["ck"].update(metro={"0":3}),
    lambda s:s["ck"].update(pending_progress=[[0,3]]),
    lambda s:s["ck"].update(merchant={"owner":0,"resource":5,"hex":0}),
    lambda s:s["ck"].update(choice={"kind":"spy","actor":0,"queue":[],"offered":None,"removed":None}),
    lambda s:s.update(phase="trade_response"),
    lambda s:s.update(phase="choose_gold"),
    lambda s:s.update(phase="choose_progress"),
    lambda s:s.update(phase="choose_city_loss"),
    lambda s:s.update(phase="retreat_knight"),
    lambda s:s.update(phase="progress_choice"),
])
def test_native_snapshot_rejects_unsafe_deferred_state(mutation):
    from catan_engine._catan_native import NativeGame
    from catan_engine.rust_backend import _initial_state
    from catan_engine.seafarers import SeafarersGame
    state=_initial_state(SeafarersGame("base",3,seed=1,cities_knights=True))
    mutation(state)
    with pytest.raises(ValueError):NativeGame(json.dumps(state))


@pytest.mark.parametrize("scenario,players", [("new-shores",3),("four-islands",4),("fog-islands",3),
                                               ("through-the-desert",4),("oceania",3),
                                               ("new-shores",6),("four-islands",5),("fog-islands",6),
                                               ("through-the-desert",5)])
def test_seafarers_maps_match_ship_actions_pirates_island_scoring_and_fog(scenario, players):
    seed=11
    py=SeafarersEnv(scenario,players,500,fast=True)
    rs=RustSeafarersEnv(scenario,players,500)
    a,b=py.reset(seed=seed),rs.reset(seed=seed)
    policies=[RandomPolicy(seed*1009+p,favor_building=True) for p in range(players)]
    diff=lambda x,y:differences(x,y,unordered=("routes",))
    assert not diff(a,b),diff(a,b)[:4]
    while py.actor is not None:
        actor=py.actor;action=policies[actor].choose_action(a)
        expected=py.step(actor,action);actual=rs.step(actor,action)
        assert not diff(expected,actual),(scenario,players,py.steps,action,diff(expected,actual)[:5])
        a=expected["observation"]
    assert RustSeafarersEnv.replay(rs.replay_record()).fingerprint()==rs.fingerprint()


@pytest.mark.parametrize("card", __import__("test_cities_knights_progress").PLAYABLE_PROGRESS)
def test_all_progress_cards_have_matching_legal_choices_and_transitions(card):
    from test_cities_knights_progress import _progress_game
    from catan_engine.rust_backend import RustGame
    py=_progress_game(card)
    rs=RustGame(py)
    canonical=lambda a:sorted(a,key=lambda item:json.dumps(item,sort_keys=True))
    assert canonical(py._legal_actions(0))==canonical(rs._legal_actions(0))
    actions=[a for a in py._legal_actions(0) if a.get("card")==card]
    from catan_engine._catan_native import NativeGame
    for action in actions:
        candidate=deepcopy(py);native=RustGame(candidate)
        candidate.act(0,deepcopy(action));native.act(0,action)
        NativeGame(native.native.state())  # placement orders stay consistent after removals (Diplomat)
        for viewer in range(3):
            expected=candidate.view(viewer);actual=native.view(viewer)
            expected["legal_actions"]=canonical(expected["legal_actions"])
            actual["legal_actions"]=canonical(actual["legal_actions"])
            assert not differences(expected,actual,unordered=("routes",)),(card,action,viewer,differences(expected,actual,unordered=("routes",))[:5])


@pytest.mark.parametrize("scenario,players,rule",[("base",3,"paired"),("base",6,"paired"),
    ("base",5,"classic"),("new-shores",3,"paired"),("four-islands",4,"paired"),
    ("fog-islands",6,"paired"),("through-the-desert",4,"paired"),("oceania",3,"paired")])
def test_ck_and_combined_agent_observations_match(scenario,players,rule):
    complete=(scenario,players) in {("base",3),("four-islands",4),("fog-islands",6)}
    cap=5000 if complete else 600
    seed=12;py=SeafarersEnv(scenario,players,cap,cities_knights=True,turn_rule=rule,fast=True)
    rs=RustSeafarersEnv(scenario,players,cap,cities_knights=True,turn_rule=rule)
    a,b=py.reset(seed=seed),rs.reset(seed=seed)
    diff=lambda x,y:differences(x,y,unordered=("routes",))
    assert not diff(a,b),diff(a,b)[:5]
    policies=[RandomPolicy(seed*1009+p,favor_building=True) for p in range(players)]
    while py.actor is not None:
        actor=py.actor;action=policies[actor].choose_action(a)
        expected=py.step(actor,action);actual=rs.step(actor,action)
        assert not diff(expected,actual),(scenario,players,py.steps,action,diff(expected,actual)[:5])
        a=expected["observation"]
        if py.steps%250==0 or py.terminated:
            for viewer in range(players):
                assert not diff(py.observe(viewer),rs.observe(viewer))
    if complete:assert py.terminated and rs.terminated
    assert RustSeafarersEnv.replay(rs.replay_record()).fingerprint()==rs.fingerprint()


@pytest.mark.parametrize("scenario,ck",[("base",False),("new-shores",False),("fog-islands",False),("base",True),("fog-islands",True)])
def test_native_room_roundtrip_and_host_controls_preserve_playable_state(scenario,ck):
    from catan_engine.rust_backend import RustPlayableGame
    from catan_engine.seafarers_server import RoomApplication
    app=RoomApplication(backend="rust",jev_available=False)
    room,host=app.create({"scenario_id":scenario,"player_count":3,"seed":2,
                          "expansions":["cities_knights"] if ck else []})
    other,_=room.join("Friend")
    third,_=room.join("Third")
    for token in (host,other,third):room.configure(token,{"revision":room.revision,"ready":True})
    room.start(host,room.revision)
    assert isinstance(room.game,RustPlayableGame)
    tokens={0:host,1:other,2:third}
    for _ in range(20):
        actor=min(room.game.acting_players)
        action=room.game.view(actor)["legal_actions"][0]
        if action["type"] in {"propose_trade","discard"}:break
        room.act(tokens[actor],action,room.revision)
    expected=room.game.to_python()
    for player in range(3):
        left=expected.view(player);right=room.game.view(player)
        canonical=lambda actions:sorted(actions,key=lambda a:json.dumps(a,sort_keys=True))
        left["legal_actions"]=canonical(left["legal_actions"]);right["legal_actions"]=canonical(right["legal_actions"])
        assert left==right
    room.test_control(host,{"revision":room.revision,"command":"enable"})
    room.test_control(host,{"revision":room.revision,"command":"save"})
    room.test_control(host,{"revision":room.revision,"command":"restore"})
    assert isinstance(room.game,RustPlayableGame)
    with pytest.raises(ValueError):room.test_control(host,{"revision":room.revision,"command":"invalid"})
    assert isinstance(room.game,RustPlayableGame)
    if not ck:
        snapshot=room.export_test_case(host)
        room.test_control(host,{"revision":room.revision,"command":"import","snapshot":snapshot})
        assert isinstance(room.game,RustPlayableGame)
    room.test_control(host,{"revision":room.revision,"command":"disable"})
    assert room.view(other)["game"]["you"]["id"]==1
    assert all("resources" not in p for p in room.report(host)["state"]["players"])


def test_native_local_bots_can_complete_a_room():
    from catan_engine.seafarers_server import RoomApplication
    app=RoomApplication(backend="rust",jev_available=False)
    room,host=app.create({"scenario_id":"base","player_count":3,"seed":3})
    room.fill_bots(host,room.revision)
    room.configure(host,{"revision":room.revision,"ready":True})
    room.bots_paused=True
    room.start(host,room.revision)
    policy=RandomPolicy(123,favor_building=True)
    for _ in range(5000):
        if room.game.winner is not None:break
        actor=min(room.game.acting_players)
        if actor==0:
            observation=room.game.bot_observation(actor)
            action=policy.choose_action(observation)
            room.act(host,action,room.revision)
        else:
            room.bot_control(host,{"revision":room.revision,"command":"step"})
    assert room.game.winner is not None


@pytest.mark.parametrize('level,owns_metropolis',[(3,False),(4,True)])
def test_crane_metropolis_action_templates_and_upgrades_match_existing_contract(level,owns_metropolis):
    from test_cities_knights_progress import _progress_game
    from catan_engine.model import BuildingKind
    from catan_engine.rust_backend import RustGame
    py=_progress_game('CRANE')
    own=[v for v,b in py.board.buildings.items() if b.owner==0]
    for v in own:py.board.buildings[v].kind=BuildingKind.CITY
    py.players[0].improvements['SCIENCE']=level
    if owns_metropolis:
        py.board.buildings[own[0]].kind=BuildingKind.METROPOLIS
        py.metropolis_tracks[own[0]]='SCIENCE'
    canonical=lambda actions:sorted(actions,key=lambda a:json.dumps(a,sort_keys=True))
    native=RustGame(py)
    assert canonical(py._legal_actions(0))==canonical(native._legal_actions(0))
    actions=[a for a in py._legal_actions(0) if a.get('card')=='CRANE' and a.get('track')=='SCIENCE']
    assert len(actions)==2
    for action in actions:
        expected=deepcopy(py);actual=RustGame(expected)
        expected.act(0,deepcopy(action));actual.act(0,action)
        for viewer in range(3):
            left,right=expected.view(viewer),actual.view(viewer)
            left['legal_actions']=canonical(left['legal_actions']);right['legal_actions']=canonical(right['legal_actions'])
            assert left==right


def test_builder_games_match_across_backends_seed_102_board_502():
    """Regression: this 4p Builder game diverged (winner 2 vs 0) when the native
    view sorted ``layout.hexes``; the Builder's floating-point production sums
    then broke a robber-placement tie differently at decision 240 (turn 65),
    although the engine states agreed at every step."""
    from catan_engine.headless import play_game
    rows = {backend: play_game(102, ["builder"] * 4, players=4, board_seed=502, backend=backend,
                               stats=False, keep_replay=True) for backend in ("python", "rust")}
    for row in rows.values():
        assert row["outcome"] == "completed", row["error"]
    py, rs = rows["python"], rows["rust"]
    assert (py["winner"], py["turns"], py["steps"]) == (2, 122, len(py["replay"]["decisions"]))
    assert (rs["winner"], rs["turns"], rs["steps"], rs["true_scores"]) == (py["winner"], py["turns"], py["steps"], py["true_scores"])
    assert rs["replay"]["decisions"] == py["replay"]["decisions"]
