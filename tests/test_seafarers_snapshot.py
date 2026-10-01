from copy import deepcopy
from dataclasses import replace
import json
import random

import pytest

from catan_engine.model import Resource, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_server import Room, StaleRevision
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot
from catan_engine.seafarers_testing import edit_position, prepare_play


SCENARIOS = ["base", "new-shores", "four-islands", "through-the-desert", "oceania", "fog-islands"]


def roundtrip(game):
    document = json.loads(json.dumps(export_snapshot(game)))
    loaded = import_snapshot(document)
    assert export_snapshot(loaded) == document
    assert loaded.board is loaded.scenario.board
    assert loaded.rng.getstate() == game.rng.getstate()
    for pid in range(len(game.players)):
        assert loaded.view(pid) == game.view(pid)
    return loaded


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("players", [3, 4])
def test_all_maps_preserve_setup_and_continue_identically(scenario, players):
    game = SeafarersGame(scenario, players, seed=17)
    for p in game.players:
        p.is_bot = True
    loaded = roundtrip(game)
    for _ in range(40):
        actor = game.acting_players[0]
        assert game.bot_step(actor) == loaded.bot_step(actor)
    assert export_snapshot(game) == export_snapshot(loaded)
    roundtrip(game)


def action_game():
    game = SeafarersGame("new-shores", 3, seed=17)
    for p in game.players:
        p.is_bot = True
    while game.phase.startswith("setup_"):
        game.bot_step(game.acting_players[0])
    return prepare_play(game, {"player": 0, "phase": "action"})


def grant(game, player, resource, amount):
    game.bank[resource] -= amount
    game.players[player].resources[resource] += amount


def test_manual_checkpoint_preserves_card_age_history_and_random_theft():
    game = action_game()
    game = edit_position(game, {"kind": "card", "player": 0, "card": "KNIGHT", "destination": "ready"})
    game = edit_position(game, {"kind": "card", "player": 0, "card": "VICTORY_POINT", "destination": "new"})
    grant(game, 1, Resource.BRICK, 4)
    grant(game, 1, Resource.ORE, 4)
    game.act(0, {"type": "play_development", "card": "KNIGHT"})
    destination = next(a for a in game._legal_actions(0) if a["token"] == "robber"
                       and 1 in game._victims(0, "robber", a["hex"]))
    game.act(0, destination)
    assert game.phase == "steal"
    loaded = roundtrip(game)
    for candidate in (game, loaded):
        candidate.act(0, {"type": "steal", "victim": 1})
    assert export_snapshot(game) == export_snapshot(loaded)


def test_pending_discard_roundtrip_resolves_same_seven():
    game = action_game()
    game.phase = "roll"
    grant(game, 1, Resource.ORE, 10)
    game._resolve_roll(0, (3, 4))
    assert game.phase == "discard"
    loaded = roundtrip(game)
    for candidate in (game, loaded):
        candidate.bot_step(candidate.acting_players[0])
    assert export_snapshot(game) == export_snapshot(loaded)


def test_pending_trade_roundtrip_preserves_full_bundles_and_response():
    game = action_game()
    grant(game, 0, Resource.BRICK, 2)
    grant(game, 1, Resource.ORE, 2)
    game.act(0, {"type": "propose_trade", "to": 1, "give": {"BRICK": 2}, "receive": {"ORE": 2}})
    loaded = roundtrip(game)
    for candidate in (game, loaded):
        candidate.act(1, {"type": "accept_trade", "id": candidate.pending_trade["id"]})
    assert export_snapshot(game) == export_snapshot(loaded)


def test_gold_and_free_route_resume_state_roundtrip():
    game = action_game()
    game = edit_position(game, {"kind": "card", "player": 0, "card": "ROAD_BUILDING", "destination": "ready"})
    game.act(0, {"type": "play_development", "card": "ROAD_BUILDING"})
    roundtrip(game)
    game._begin_discovery_gold(0, 2)
    loaded = roundtrip(game)
    for candidate in (game, loaded):
        candidate.act(0, {"type": "choose_gold", "resources": ["ORE", "WOOL"]})
    assert game.phase == "road_building"
    assert export_snapshot(game) == export_snapshot(loaded)


def test_real_fog_discovery_survives_reload_with_deck_and_map_truth():
    game = SeafarersGame("fog-islands", 3, seed=17)
    for p in game.players:
        p.is_bot = True
    for _ in range(800):
        game.bot_step(game.acting_players[0])
        if game.discovered_fog:
            break
    assert game.discovered_fog
    loaded = roundtrip(game)
    for _ in range(20):
        assert game.bot_step(game.acting_players[0]) == loaded.bot_step(loaded.acting_players[0])
    assert export_snapshot(game) == export_snapshot(loaded)


def test_decoder_rejects_executable_unknown_records_duplicate_keys_and_deep_nesting():
    doc = export_snapshot(SeafarersGame("new-shores", 3, 17))
    unknown = deepcopy(doc)
    unknown["state"] = {"kind": "record", "type": "subprocess.Popen", "fields": {}}
    duplicate = deepcopy(doc)
    duplicate["state"]["items"].append(deepcopy(duplicate["state"]["items"][0]))
    nested = {}
    for _ in range(40):
        nested = {"a": nested}
    for invalid in (unknown, duplicate, nested, {**doc, "version": True}, {**doc, "unexpected": 1}):
        with pytest.raises(ValueError):
            import_snapshot(invalid)


@pytest.mark.parametrize("mutation", [
    lambda g: setattr(g, "acting_players", [True]),
    lambda g: setattr(g, "current_player", -1),
    lambda g: setattr(g, "phase", "unknown"),
    lambda g: setattr(g, "gold_resume_phase", "game_over"),
    lambda g: g.bank.update({Resource.ORE: -1}),
    lambda g: g.players[1].resources.update({Resource.BRICK: 19}),
    lambda g: g.development_deck.extend(["VICTORY_POINT"] * 10),
    lambda g: setattr(g, "cities_knights", True),
    lambda g: g.board.edges.update({"e000": replace(g.board.edges["e000"], allows=frozenset())}),
    lambda g: setattr(g, "pending_trade", {"id": 1}),
])
def test_invalid_state_is_rejected(mutation):
    game = SeafarersGame("new-shores", 3, 17)
    mutation(game)
    with pytest.raises(ValueError):
        import_snapshot(export_snapshot(game))


def room():
    table = Room("TEST", "new-shores", 3, "Host", seed=17)
    guest, _ = table.join("Friend")
    table.configure(guest, {"revision": table.revision, "ready": True})
    table.configure(table.host_token, {"revision": table.revision, "ready": True})
    table.fill_bots(table.host_token, table.revision)
    table.start(table.host_token, table.revision)
    return table, guest


def control(table, command, **extra):
    table.test_control(table.host_token, {"revision": table.revision, "command": command, **extra})


def test_room_import_is_host_only_atomic_and_preserves_seat_control():
    table, guest = room()
    with pytest.raises(ValueError, match="enable test mode"):
        table.export_test_case(table.host_token)
    control(table, "enable")
    document = table.export_test_case(table.host_token)
    assert table.host_token not in json.dumps(document) and guest not in json.dumps(document)
    with pytest.raises(PermissionError):
        table.export_test_case(guest)
    with pytest.raises(PermissionError):
        table.test_control(guest, {"revision": table.revision, "command": "import", "snapshot": document})
    control(table, "save")
    before = export_snapshot(table.game)
    checkpoint = export_snapshot(table.test_checkpoint)
    revision = table.revision
    with pytest.raises(ValueError):
        control(table, "import", snapshot={**document, "version": 999})
    assert table.revision == revision and export_snapshot(table.game) == before
    assert export_snapshot(table.test_checkpoint) == checkpoint
    with pytest.raises(StaleRevision):
        table.test_control(table.host_token, {"revision": revision - 1, "command": "import", "snapshot": document})
    control(table, "edit")
    with pytest.raises(ValueError, match="draft"):
        control(table, "import", snapshot=document)
    control(table, "cancel")
    imported = import_snapshot(document)
    imported.players[0].name = "Imported stranger"
    imported.players[0].is_bot = True
    control(table, "import", snapshot=export_snapshot(imported))
    assert table.game.players[0].name == "Host" and not table.game.players[0].is_bot
    assert table.seat_for(guest) == 1
    assert table.bots_paused and table.test_checkpoint is not None
    assert export_snapshot(table.game) == before


def test_room_rejects_other_map_or_player_count():
    table, _ = room()
    control(table, "enable")
    for scenario, n in (("four-islands", 3), ("new-shores", 4)):
        with pytest.raises(ValueError, match="match this room"):
            control(table, "import", snapshot=export_snapshot(SeafarersGame(scenario, n, 17)))


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 7, 1234])
def test_seeded_ports_and_fog_permutations_are_valid(scenario, seed):
    roundtrip(SeafarersGame(scenario, 4, seed))


def reveal_fog(game, reverse=False):
    """Exercise real reveal/topology updates in two different discovery orders."""
    for hid in sorted(game.fog_truth, reverse=reverse):
        if hid in game.discovered_fog:
            continue
        edge = next(edge for edge in game.board.edges.values()
                    if edge.a in game.board.hexes[hid].vertices)
        gold = game._discover_from_ship(0, edge.id)
        if gold:
            game._begin_discovery_gold(0, gold)
            game.act(0, {"type": "choose_gold", "resources": ["ORE"] * gold})


@pytest.mark.parametrize("scenario", ["fog-islands", "oceania"])
@pytest.mark.parametrize("seed", [0, 7, 1234])
@pytest.mark.parametrize("reverse", [False, True])
def test_discovered_island_components_accept_seed_and_discovery_order(scenario, seed, reverse):
    game = SeafarersGame(scenario, 4, seed)
    reveal_fog(game, reverse)
    assert game.discovered_fog == set(game.fog_truth)
    roundtrip(game)


@pytest.mark.parametrize("part", ["terrain", "number"])
def test_coherent_visible_hex_tampering_is_rejected(part):
    game = SeafarersGame("fog-islands", 3, 17)
    hid = next(hid for hid, h in game.board.hexes.items()
               if hid not in game.fog_truth and h.terrain is Terrain.FOREST)
    hex_ = game.board.hexes[hid]
    if part == "terrain":
        hex_ = replace(hex_, terrain=Terrain.MOUNTAINS)
    else:
        hex_ = replace(hex_, number=2 if hex_.number != 2 else 3)
    game.board.hexes[hid] = hex_
    for layout in (game.layout, game.scenario.layout):
        layout["hexes"][hid].update(terrain=hex_.terrain.name.lower(), number=hex_.number)
    with pytest.raises(ValueError, match="fixed terrain or number"):
        import_snapshot(export_snapshot(game))


@pytest.mark.parametrize("part", ["positions", "tokens"])
def test_coherent_port_tampering_is_rejected(part):
    game = SeafarersGame("new-shores", 3, 17)
    ports = list(game.scenario.ports)
    if part == "positions":
        first, second = ports[:2]
        ports[0] = replace(first, vertices=second.vertices)
        ports[1] = replace(second, vertices=first.vertices)
    else:
        port = ports[0]
        ports[0] = replace(port, ratio=2, resource=Resource.ORE if port.resource != Resource.ORE else Resource.BRICK)
    game.scenario = replace(game.scenario, ports=tuple(ports))
    shown = [{"id": p.id, "vertices": list(p.vertices), "ratio": p.ratio,
              "resource": p.resource.name.lower() if p.resource else None} for p in ports]
    game.layout["ports"] = shown
    game.scenario.layout["ports"] = deepcopy(shown)
    with pytest.raises(ValueError, match="port (positions|token pool)"):
        import_snapshot(export_snapshot(game))


@pytest.mark.parametrize("part", ["terrain", "number"])
def test_coherent_hidden_fog_pool_tampering_is_rejected(part):
    game = SeafarersGame("fog-islands", 3, 17)
    hid = next(hid for hid, (terrain, _) in game.fog_truth.items() if terrain is Terrain.FOREST)
    terrain, number = game.fog_truth[hid]
    game.fog_truth[hid] = ((Terrain.GOLD, number) if part == "terrain" else
                         (terrain, 2 if number != 2 else 3))
    game.scenario = replace(game.scenario, fog_truth=dict(game.fog_truth))
    with pytest.raises(ValueError, match="fog (terrain|token) pool"):
        import_snapshot(export_snapshot(game))


def test_initial_island_scoring_regions_cannot_be_reassigned():
    game = SeafarersGame("through-the-desert", 3, 17)
    foreign = next(v for v, region in game.scenario.island_by_vertex.items() if region != "main")
    game.scenario.island_by_vertex[foreign] = "main"
    with pytest.raises(ValueError, match="initial island mapping"):
        import_snapshot(export_snapshot(game))


def test_discovered_connected_land_cannot_be_split_into_fake_scoring_regions():
    game = SeafarersGame("oceania", 4, 7)
    reveal_fog(game)
    vertex = next(iter(game.scenario.island_by_vertex))
    game.scenario.island_by_vertex[vertex] = "forged-island"
    with pytest.raises(ValueError, match="island labels"):
        import_snapshot(export_snapshot(game))


def test_everyone_trade_roundtrip_after_one_decline():
    game = action_game()
    grant(game, 0, Resource.BRICK, 2)
    grant(game, 2, Resource.ORE, 2)
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"BRICK": 2}, "receive": {"ORE": 2}})
    roundtrip(game)
    game.act(1, {"type": "reject_trade", "id": game.pending_trade["id"]})
    loaded = roundtrip(game)
    assert loaded.acting_players == [2]
    for candidate in (game, loaded):
        candidate.act(2, {"type": "accept_trade", "id": candidate.pending_trade["id"]})
    assert export_snapshot(game) == export_snapshot(loaded)


def test_everyone_snapshot_rejects_sender_as_responder():
    game = action_game()
    grant(game, 0, Resource.BRICK, 2)
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"BRICK": 2}, "receive": {"ORE": 2}})
    game.acting_players = [0, 1, 2]
    with pytest.raises(ValueError, match="trade actor"):
        import_snapshot(export_snapshot(game))


@pytest.mark.parametrize('target', [5, 18, 30])
def test_custom_target_survives_snapshot_and_room_import(target):
    game = action_game()
    game.target_score = target
    loaded = roundtrip(game)
    assert loaded.target_score == loaded.view(0)['scenario']['target_score'] == target
    room = Room('CUSTOM', 'new-shores', 3, 'Host', seed=17)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    room.test_control(room.host_token, {'revision': room.revision, 'command': 'enable'})
    room.test_control(room.host_token, {'revision': room.revision, 'command': 'import', 'snapshot': export_snapshot(game)})
    assert room.view(room.host_token)['target_score'] == target
    room.test_control(room.host_token, {'revision': room.revision, 'command': 'restore'})
    assert room.view(room.host_token)['target_score'] == target


@pytest.mark.parametrize('target', [0, 4, 31, True])
def test_snapshot_rejects_invalid_custom_target(target):
    game = action_game()
    game.target_score = target
    with pytest.raises(ValueError):
        import_snapshot(export_snapshot(game))
