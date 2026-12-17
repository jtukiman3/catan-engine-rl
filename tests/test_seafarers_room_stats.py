"""Room box scores: complete move log, verification against the live game, redaction and the API."""
from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from catan_engine import seafarers_room_stats as room_stats
from catan_engine.rl import RandomPolicy
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_room_stats import RoomStats, public_box_score, rng_words
from catan_engine.seafarers_server import RoomApplication, make_handler


class FakeJev:
    """Stands in for the JEV client: answers instantly with a seeded random policy."""

    def __init__(self, seed: int) -> None:
        self.policy = RandomPolicy(seed, favor_building=True)
        self.recent_actions: list = []
        self.transport = None
        self.request_count = 0

    def choose_action(self, observation):
        self.request_count += 1
        return self.policy.choose_action(observation)


def wait_for_jev(room):
    end = time.monotonic() + 10
    while room._jev_job is not None:
        assert time.monotonic() < end, "JEV job did not finish"
        time.sleep(0.002)


class Driver:
    """Plays every human seat with a seeded random policy and pumps bots synchronously."""

    def __init__(self, room, tokens: dict[int, str], seed: int = 11) -> None:
        self.room, self.tokens = room, tokens
        self.policies = {seat: RandomPolicy(seed + seat, favor_building=True) for seat in tokens}

    def step(self) -> None:
        room = self.room
        wait_for_jev(room)
        with room.lock:
            actors = room._acting_players()
            humans = [p for p in actors if not room.seats[p]["bot"]]
            if not humans:
                if room.bots_paused:
                    raise AssertionError("bots are paused while only bots can act")
                room._pump_bots()
                return
            player = humans[0]
            observation = bot_observation(room.game, player)
        action = self.policies[player].choose_action(observation)
        room.act(self.tokens[player], action, room.revision)

    def until(self, done, limit: int = 20000) -> None:
        for _ in range(limit):
            if self.room.game.winner is not None or done():
                wait_for_jev(self.room)
                return
            self.step()
        raise AssertionError("the game did not reach the requested point")

    def finish(self) -> None:
        self.until(lambda: False)
        assert self.room.game.winner is not None


def spy_action_events(room) -> list[str]:
    calls: list[str] = []
    original = room._action_event

    def spy(message, *args, **kwargs):
        calls.append(message)
        return original(message, *args, **kwargs)

    room._action_event = spy
    return calls


def chosen_dice(room, host, die1: int, die2: int) -> None:
    """Enable test mode, roll chosen dice for the current player and resume play."""
    room.test_control(host, {"revision": room.revision, "command": "enable"})
    room.test_control(host, {"revision": room.revision, "command": "seat", "player": room.game.current_player})
    room.test_control(host, {"revision": room.revision, "command": "roll", "die1": die1, "die2": die2,
                             **({"event": "SCIENCE"} if room.game.cities_knights else {})})
    room.test_control(host, {"revision": room.revision, "command": "disable"})


def started_room(*, backend="python", scenario="base", players=3, seed=5, policy="local", guest=False,
                 expansions=None, jev_factory=None, target_score=None):
    app = RoomApplication(backend=backend, jev_available=jev_factory is not None, jev_policy_factory=jev_factory)
    room, host = app.create({"scenario_id": scenario, "player_count": players, "seed": seed,
                             "expansions": expansions or [],
                             **({"target_score": target_score} if target_score else {})})
    tokens = {0: host}
    if guest:
        token, seat = room.join("Guest")
        tokens[seat] = token
    room.fill_bots(host, room.revision, policy=policy)
    for token in tokens.values():
        room.configure(token, {"revision": room.revision, "ready": True})
    return app, room, host, tokens


def test_every_decision_path_is_logged_once_in_order_and_verified():
    app, room, host, tokens = started_room(players=4, seed=21, policy="builder", guest=True,
                                           jev_factory=lambda seats, limit: {})
    guest = tokens[1]
    room.preferences(guest, {"revision": room.revision, "auto_decline_trades": True})
    # Seat 3 is a JEV bot (instant fake client); seat 2 stays Builder.
    room.seats[3]["bot_policy"] = "jev"
    room._jev_policies[3] = FakeJev(3)
    calls = spy_action_events(room)
    room.start(host, room.revision)
    driver = Driver(room, tokens)
    driver.until(lambda: room.game.turn >= 12 and room.game.phase == "roll")
    chosen_dice(room, host, 3, 4)
    driver.until(lambda: room.game.turn >= 24)
    room.bot_control(host, {"revision": room.revision, "command": "use-local"})
    driver.finish()

    decisions = room.stats.decisions
    could_not_move = sum("could not move" in event["message"] for event in room.events)
    assert len(decisions) == len(calls) + could_not_move
    assert sum("roll" in d for d in decisions) == 1
    assert sum("automatically declined" in message for message in calls) >= 1
    assert any("rng_words" in d for d in decisions), "local bot choices record their RNG draws"
    assert "Host chose dice" in calls
    largest = max(len(json.dumps(d["action"])) for d in decisions if "action" in d)
    assert largest * 4 < room_stats.MAX_ACTION_BYTES, "real actions stay far below the size bound"

    payload = room.box_score(host)
    assert payload["status"] == "ok", (payload, room.stats.detail)
    box = payload["box_score"]
    assert {"steps", "winner", "turns", "true_scores", "live_end_state", "live.hands", "live.buildings"} <= set(box["verified"])
    assert box["game"]["steps"] == len(decisions)
    assert box["game"]["winner"] == room.game.winner and box["game"]["turns"] == room.game.turn
    assert [s["outcome"]["vp"] for s in box["seats"]] == [room.game._score(i, reveal_vp=True) for i in range(4)]
    assert sum(s["dice"]["chosen_rolls"] for s in box["seats"]) == 1
    labels = [s["label"] for s in box["seats"]]
    assert labels[:2] == ["Host", "Guest"]
    assert labels[2].endswith("(Builder/local bot)") and labels[3].endswith("(JEV/local bot)")
    full = room.stats.result(room)["box_score"]
    assert full["game"]["unattributed_cards"] == 0 and full["game"]["waterfall_mismatches"] == 0
    assert full["game"]["reconciled"] is True
    assert room.stats.result(room) is room.stats.result(room), "analyzed once per revision"


def test_box_score_is_never_exposed_before_game_over():
    _, room, host, tokens = started_room(seed=8)
    room.start(host, room.revision)
    driver = Driver(room, tokens)
    driver.until(lambda: room.game.turn >= 6)
    assert room.game.winner is None
    payload = room.box_score(host)
    assert payload == {"status": "not_over", "reason": room_stats.NOT_OVER}
    assert room.stats._cache is None
    with pytest.raises(PermissionError):
        room.box_score("not-a-token")


@pytest.mark.parametrize("command", ["apply", "restore"])
def test_test_mode_edits_make_the_box_score_unavailable(command):
    _, room, host, tokens = started_room(seed=13)
    room.start(host, room.revision)
    driver = Driver(room, tokens)
    driver.until(lambda: room.game.turn >= 4 and room.game.phase == "roll")
    control = lambda name, **data: room.test_control(host, {"revision": room.revision, "command": name, **data})
    control("enable")
    control("save")
    control("edit")
    control("cancel")
    assert room.stats.unavailable is None, "editing a draft and cancelling changes nothing"
    if command == "apply":
        control("edit")
        control("apply", player=room.game.current_player, phase="roll")
    else:
        control("restore")
    reason = room_stats.INVALIDATED[command]
    assert room.stats.unavailable == reason
    control("disable")
    driver.finish()
    assert room.box_score(host) == {"status": "unavailable", "reason": reason}


def test_imported_test_case_makes_the_box_score_unavailable():
    _, room, host, _ = started_room(seed=13)
    room.start(host, room.revision)
    room.test_control(host, {"revision": room.revision, "command": "enable"})
    snapshot = room.export_test_case(host)
    room.test_control(host, {"revision": room.revision, "command": "import", "snapshot": snapshot})
    assert room.stats.unavailable == room_stats.INVALIDATED["import"]


def finished_room(seed=17, **options):
    app, room, host, tokens = started_room(seed=seed, **options)
    room.start(host, room.revision)
    Driver(room, tokens).finish()
    return app, room, host, tokens


def test_recovered_room_without_log_and_tampering_are_unavailable_not_wrong():
    _, room, host, _ = finished_room()
    assert room.box_score(host)["status"] == "ok"
    log = deepcopy(room.stats.decisions)

    # A room restored from a save has a fresh, never-started log.
    room.stats = RoomStats()
    room.recovered = True
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.RECOVERED}
    del room.recovered
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.INCOMPLETE}

    # A log that no longer reproduces the live game gives a reason, never numbers.
    room.stats = RoomStats()
    room.stats.begin()
    room.stats.decisions = log[:-1]
    payload = room.box_score(host)
    assert payload == {"status": "unavailable", "reason": room_stats.MISMATCH}
    assert room.stats.detail, "the analyzer's reason stays on the server"

    room.stats = RoomStats()
    room.stats.begin()
    room.stats.decisions = log
    winner = room.game.winner
    loser = next(p for p in room.game.players if p.id != winner)
    first = next(r for r in loser.resources)
    loser.resources[first] += 1  # the live game no longer matches its own history
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.MISMATCH}
    loser.resources[first] -= 1
    room.revision += 1
    assert room.box_score(host)["status"] == "ok"


def test_saved_room_recovery_preserves_box_score(tmp_path):
    app = RoomApplication(save_dir=tmp_path)
    room, host = app.create({"scenario_id": "base", "player_count": 3, "seed": 7, "target_score": 5})
    code = room.code
    tokens = {0: host}
    for who in ("Bo", "Cy"):
        token, seat = room.join(who)
        tokens[seat] = token
    for token in tokens.values():
        room.configure(token, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    # Play part of the game before a simulated server restart.
    driver = Driver(room, tokens)
    for _ in range(25):
        if room.game.winner is not None:
            break
        driver.step()
    app.save_store.close()

    # Restart server, recover the room from disk, finish the game, and verify the box score.
    app2 = RoomApplication(save_dir=tmp_path)
    try:
        recovered = app2.get(code)
        assert recovered.recovered
        Driver(recovered, tokens).finish()
        payload = recovered.box_score(host)
        assert payload["status"] == "ok"
        assert payload["box_score"]["game"]["winner"] == recovered.game.winner
    finally:
        app2.save_store.close()


def test_a_failed_record_withholds_the_box_score_and_never_breaks_play():
    _, room, host, tokens = started_room(seed=3)
    room.start(host, room.revision)
    room.stats.record(room, 0, "not an action")
    assert room.stats.unavailable == room_stats.UNRECORDED
    Driver(room, tokens).finish()
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.UNRECORDED}


def test_a_result_computed_while_the_room_moves_on_is_never_served(monkeypatch):
    _, room, host, _ = finished_room(seed=17)
    original = room_stats.analyze_room

    def restored_meanwhile(record, end_state, words):
        box = original(record, end_state, words)
        room.stats.invalidate(room_stats.INVALIDATED["restore"])  # a host restore lands mid-analysis
        return box

    monkeypatch.setattr(room_stats, "analyze_room", restored_meanwhile)
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.INVALIDATED["restore"]}
    assert room.stats._cache is None


def test_a_revision_change_during_analysis_is_analyzed_again(monkeypatch):
    _, room, host, _ = finished_room(seed=17)
    original, runs = room_stats.analyze_room, []

    def busy_room(record, end_state, words):
        runs.append(1)
        if len(runs) == 1:
            room.revision += 1  # e.g. the host toggled a setting while the replay ran
        return original(record, end_state, words)

    monkeypatch.setattr(room_stats, "analyze_room", busy_room)
    assert room.box_score(host)["status"] == "ok"
    assert len(runs) == 2 and room.stats._cache[0][0] == room.revision


class WatchedLock:
    """Wraps RoomStats._compute to signal when a second viewer waits on it and when it leaves."""

    def __init__(self, lock):
        self.lock, self.guard, self.enters, self.exits = lock, threading.Lock(), 0, 0
        self.second_waiting, self.second_left = threading.Event(), threading.Event()

    def __enter__(self):
        with self.guard:
            self.enters += 1
            if self.enters == 2:
                self.second_waiting.set()
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()
        with self.guard:
            self.exits += 1
            if self.exits == 2:
                self.second_left.set()


def test_concurrent_viewers_share_one_replay(monkeypatch):
    _, room, host, _ = finished_room(seed=17)
    original, runs = room_stats.analyze_room, []
    entered, release = threading.Event(), threading.Event()

    def held(record, end_state, words):
        runs.append(1)
        entered.set()
        assert release.wait(10)
        return original(record, end_state, words)

    monkeypatch.setattr(room_stats, "analyze_room", held)
    watched = room.stats._compute = WatchedLock(room.stats._compute)
    results, errors = [], []

    def viewer():
        try:
            results.append(room.stats.result(room))
        except BaseException as error:  # surfaced below
            errors.append(error)

    first, second = threading.Thread(target=viewer), threading.Thread(target=viewer)
    first.start()
    assert entered.wait(10), "the first viewer never started its replay"
    second.start()
    assert watched.second_waiting.wait(10), "the second viewer never took its snapshot"
    with room.lock:  # the first viewer finishes its replay but cannot publish it yet
        release.set()
        assert watched.second_left.wait(10), "the second viewer never got past the replay"
    first.join(10)
    second.join(10)
    assert not first.is_alive() and not second.is_alive() and not errors, errors
    assert len(runs) == 1, "the waiting viewer reused the replay instead of repeating it"
    assert [r["status"] for r in results] == ["ok", "ok"] and results[0] is results[1]


def test_oversized_actions_keep_play_going_but_withhold_the_box_score():
    _, room, host, tokens = started_room(seed=3)
    room.start(host, room.revision)
    action = room.view(host)["game"]["legal_actions"][0]
    room.act(host, {**action, "padding": "x" * 5000}, room.revision)  # the engine ignores the extra key
    assert room.stats.unavailable == room_stats.UNRECORDED and room.stats.decisions == []
    Driver(room, tokens).finish()
    assert room.box_score(host) == {"status": "unavailable", "reason": room_stats.UNRECORDED}


def test_a_bot_choice_that_fails_after_drawing_withholds_the_box_score():
    _, room, host, _ = started_room(seed=3)
    room.bots_paused = True
    room.start(host, room.revision)
    game = room.game

    def broken(player):
        game.rng.random()
        raise RuntimeError("bot crashed after choosing")

    game.bot_step = broken
    with pytest.raises(RuntimeError):
        room.stats.bot_step(game, 1)
    assert room.stats.unavailable == room_stats.UNRECORDED
    assert game.__dict__.get("act") is None, "the observer is always removed"


def test_chosen_dice_need_the_event_die_in_cities_and_knights():
    class NativeLike:
        cities_knights = True

        def __init__(self, view):
            self._view = view

        def view(self, player):
            return self._view

    assert room_stats._last_roll(NativeLike({"last_roll": [2, 5], "event_die": "TRADE"}), 0) == ([2, 5], "TRADE")
    with pytest.raises(ValueError):
        room_stats._last_roll(NativeLike({"last_roll": [2, 5], "event_die": None}), 0)
    NativeLike.cities_knights = False
    assert room_stats._last_roll(NativeLike({"last_roll": [6, 6]}), 0) == ([6, 6], None)


def test_rng_words_counts_whole_draws_across_twists():
    import random
    rng, sizes = random.Random(9), random.Random(10)
    for _ in range(40):
        drawn = sizes.randrange(1, 1400)
        before = rng.getstate()
        for _ in range(drawn):
            rng.getrandbits(17)
        assert rng_words(before, rng.getstate()) == drawn
    before = rng.getstate()
    rng.random()
    rng.choice(range(1000))
    assert rng_words(before, rng.getstate()) == 3
    with pytest.raises(ValueError):
        rng_words(random.Random(1).getstate(), random.Random(2).getstate())


# ---------- redaction ----------

def synthetic_box():
    def seat(index):
        return {
            "seat": index, "label": f"P{index}",
            "outcome": {"won": index == 0, "vp": 10 - index, "margin_to_winner": -index, "margin_to_best_rival": 1,
                        "own_turns": 20, "special_turns": 0, "idle_turns": 3,
                        "vp_level_turn": {"3": 40}, "vp_after_round": {"5": 2}},
            "vp_sources": {"settlements": 2, "cities": 4, "vp_cards": 1},
            "vp_source_first_turn": {"vp_cards": 33},
            "awards": {"largest_army": {"gained": 1, "lost": 0}},
            "dice": {"own_roll_histogram": {"8": 2}, "chosen_rolls": 0, "start": {"pips": 20},
                     "waterfall": {"expected": 30.0, "nominal": 31, "blocked": 2, "shortage": 1, "produced": 28},
                     "nominal_by_material": {"ORE": 31}, "produced_by_material": {"ORE": 28}, "luck": 1.03,
                     "zero_production_rolls": 9, "gold": {"entitled": {}, "received": {}, "missed": {}}},
            "blocking": {"blocked_rolls": 1, "cards_blocked": {"ORE": 2}, "roll_opportunities_exposed": 5,
                         "robber_placed_on_you": 2, "pirate_placed_on_you": 0, "shortage_misses": 1,
                         "cards_missed_shortage": {"ORE": 1}, "shortage_by_bank": {"resources": 1}},
            "transfers": {"random_theft": {"robber": {"made": 2, "suffered": 1}},
                          "random_theft_origin": {"seven": 2},
                          "random_theft_cards": {"gained": {"WOOL": 1, "ORE": 1}, "lost": {"BRICK": 1}},
                          "coercive": {}, "card_theft_spy": {"gained": 0, "lost": 0},
                          "forced_discards": {"discard": 4}, "robber_moves": 2, "pirate_moves": 0},
            "flow": {"in": {"steal_robber": {"WOOL": 1, "ORE": 1}}, "out": {"discard": {"GRAIN": 3, "ORE": 1}},
                     "initial_hand": {}, "final_hand": {"LUMBER": 2, "WOOL": 1},
                     "totals": {"produced": 28, "spent": 40, "unspent_inventory": 3}},
            "trading": {"bank_by_rate": {"4:1": {"trades": 1, "given": 4, "received": 1, "discount_saved": 0}},
                        "bank_cards_given": 4, "bank_cards_received": 1, "discount_saved": 0,
                        "player": {"offers_made": 1}, "player_cards_given": 1, "player_cards_received": 1,
                        "harbor_exchanges": 0},
            "building": {"counts": {"city": 2}, "first_turn": {"city": 30}, "paid_routes": 4, "free_routes": 0,
                         "roads_on_board": 6, "ships_on_board": 0, "settlements_on_board": 2,
                         "cities_on_board": 2, "new_islands": 0, "first_island_turn": None, "fog_revealed": 0,
                         "longest_route": 5},
            "inventory": {"mean_hand_at_turn_end": 3.5, "turns_ending_over_limit": 1},
            "cards": {"development_bought": {"KNIGHT": 2, "VICTORY_POINT": 1, "MONOPOLY": 1},
                      "development_played": {"KNIGHT": 2}, "development_unplayed": {"MONOPOLY": 1},
                      "knights_played": 2},
            "efficiency": {"vp_per_turn": 0.5, "bank_dependence": 0.1, "forced_loss_share": 0.05},
        }
    return {"status": "ok", "verified": ["steps", "live_end_state"], "labels": ["P0", "P1", "P2"],
            "game": {"scenario": "base", "players": 3, "cities_knights": False, "turns": 60, "rolls": 61,
                     "winner": 0, "steps": 500, "dice_histogram": {"7": 10}, "truncated": False, "seed": 99,
                     "game_key": "abc", "ledger_entries": 900},
            "seats": [seat(i) for i in range(3)], "ledger": [{"source": 1, "target": 0}]}


def test_viewer_sees_own_private_detail_and_only_counts_for_others():
    box = synthetic_box()
    original = deepcopy(box)
    public = public_box_score(box, 1)
    assert box == original, "redaction is pure"
    assert "ledger" not in public and "seed" not in public["game"] and "game_key" not in public["game"]
    me, other = public["seats"][1], public["seats"][2]
    assert me["redacted"] is False and other["redacted"] is True
    assert me["private"] == {"stolen_cards": {"WOOL": 1, "ORE": 1}, "lost_cards": {"BRICK": 1},
                             "discarded_cards": {"GRAIN": 3, "ORE": 1}, "final_hand": {"LUMBER": 2, "WOOL": 1},
                             "development_bought": {"KNIGHT": 2, "VICTORY_POINT": 1, "MONOPOLY": 1},
                             "development_unplayed": {"MONOPOLY": 1}}
    assert other["private"] == {"stolen_cards": 2, "lost_cards": 1, "discarded_cards": 4, "final_hand": 3,
                                "development_bought": 4, "development_unplayed": 1}
    for seat in public["seats"]:
        # Public play and end-of-game reveals stay for everyone.
        assert seat["vp_sources"]["vp_cards"] == 1 and seat["cards"]["development_played"] == {"KNIGHT": 2}
        assert seat["dice"]["waterfall"]["produced"] == 28 and seat["blocking"]["cards_blocked"] == {"ORE": 2}
        assert seat["trading"]["bank_by_rate"]["4:1"]["given"] == 4 and seat["flow_totals"]["spent"] == 40
        # Never sent: raw flows, unrevealed card identities and VP-card timing.
        assert "flow" not in seat and "vp_source_first_turn" not in seat
        assert "vp_level_turn" not in seat["outcome"] and "start" not in seat["dice"]
        assert "development_bought" not in seat["cards"] and "development_unplayed" not in seat["cards"]
        assert "random_theft_cards" not in seat["transfers"]


def test_spectators_and_unknown_viewers_get_every_seat_redacted():
    for viewer in (None, 7):
        public = public_box_score(synthetic_box(), viewer)
        assert all(seat["redacted"] for seat in public["seats"])
        text = json.dumps(public["seats"])
        assert "LUMBER" not in text and "MONOPOLY" not in text and "VICTORY_POINT" not in text


def test_cities_and_knights_progress_identities_are_redacted():
    box = synthetic_box()
    for seat in box["seats"]:
        seat["cards"].update({"progress_drawn": {"SCIENCE": 2}, "progress_drawn_cards": {"ALCHEMIST": 1, "INVENTOR": 1},
                              "progress_played": {"ALCHEMIST": 1}, "progress_discarded": {"INVENTOR": 1},
                              "progress_unplayed": {}, "improvements": {"SCIENCE": 2}})
    public = public_box_score(box, 0)
    mine, theirs = public["seats"][0], public["seats"][1]
    assert mine["private"]["progress_drawn_cards"] == {"ALCHEMIST": 1, "INVENTOR": 1}
    assert theirs["private"]["progress_drawn_cards"] == 2 and theirs["private"]["progress_discarded"] == 1
    assert theirs["private"]["progress_unplayed"] == 0
    assert theirs["cards"]["progress_played"] == {"ALCHEMIST": 1} and theirs["cards"]["progress_drawn"] == {"SCIENCE": 2}
    assert "INVENTOR" not in json.dumps(theirs)


def test_room_payload_redacts_real_box_scores_per_seat():
    _, room, host, _ = finished_room(seed=29)
    full = room.stats.result(room)["box_score"]
    payload = room.box_score(host)
    assert payload["status"] == "ok"
    public = payload["box_score"]
    assert public["viewer"] == 0
    assert public["seats"][0]["private"]["final_hand"] == full["seats"][0]["flow"]["final_hand"]
    for index in (1, 2):
        seat, truth = public["seats"][index], full["seats"][index]
        assert seat["redacted"] is True
        assert seat["private"]["final_hand"] == truth["flow"]["totals"]["unspent_inventory"]
        assert all(isinstance(value, int) for value in seat["private"].values())
    assert len(json.dumps(payload)) < 40_000, "the payload stays small (no ledger)"


def test_stats_endpoint_serves_the_viewers_box_score_over_http():
    app, room, host, _ = finished_room(seed=31)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/api/rooms/{room.code}/stats"
        with urlopen(Request(url, headers={"Authorization": f"Bearer {host}"}), timeout=30) as response:
            body = json.loads(response.read())
        assert body["status"] == "ok" and body["box_score"]["viewer"] == 0
        assert [s["redacted"] for s in body["box_score"]["seats"]] == [False, True, True]
        with pytest.raises(HTTPError) as denied:
            urlopen(Request(url, headers={"Authorization": "Bearer nope"}), timeout=30)
        assert denied.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_rust_room_replays_in_python_and_cross_checks_the_native_end_state():
    pytest.importorskip("catan_engine._catan_native")
    _, room, host, tokens = started_room(backend="rust", seed=9, policy="mcts", players=3)
    calls = spy_action_events(room)
    room.start(host, room.revision)
    driver = Driver(room, tokens)
    driver.until(lambda: room.game.turn >= 4 and room.game.phase == "roll")
    chosen_dice(room, host, 2, 6)  # test controls round-trip the native game through Python
    room.bot_control(host, {"revision": room.revision, "command": "use-local"})
    driver.finish()
    assert len(room.stats.decisions) == len(calls)
    assert sum("roll" in d for d in room.stats.decisions) == 1
    payload = room.box_score(host)
    assert payload["status"] == "ok", (payload, room.stats.detail)
    full = room.stats.result(room)["box_score"]
    assert full["game"]["engine"] == "rust-catan-v1"
    assert {"live_end_state", "live.hands", "live.buildings", "live.true_scores"} <= set(full["verified"])
    assert [s["label"] for s in full["seats"]][1].endswith("(MCTS/local bot)")


@pytest.mark.parametrize("backend,scenario,ck,target", [
    # The Python engine is slow on Seafarers maps; a lower target keeps that game short.
    ("python", "new-shores", False, 6), ("python", "base", True, None), ("rust", "new-shores", True, 10)])
def test_seafarers_and_cities_knights_rooms_reproduce(backend, scenario, ck, target):
    if backend == "rust":
        pytest.importorskip("catan_engine._catan_native")
    _, room, host, tokens = started_room(backend=backend, scenario=scenario, seed=4, target_score=target,
                                         expansions=["cities_knights"] if ck else [])
    room.start(host, room.revision)
    driver = Driver(room, tokens)
    driver.until(lambda: room.game.turn >= 6 and room.game.phase == "roll")
    chosen_dice(room, host, 1, 6)
    driver.finish()
    payload = room.box_score(host)
    assert payload["status"] == "ok", (payload, room.stats.detail)
    seat = payload["box_score"]["seats"][0]
    assert ("progress_drawn_cards" in seat["private"]) is ck and ("knights" in seat["cards"]) is ck
