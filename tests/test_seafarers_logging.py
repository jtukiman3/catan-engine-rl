from copy import deepcopy

from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_logging import action_description
from catan_engine.seafarers_server import Room


def test_bot_events_describe_real_actions_in_revision_order():
    room = Room('LOGS', 'new-shores', 3, 'Host', seed=42)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    for _ in range(2):
        room.act(room.host_token, room.game.view(0)['legal_actions'][0], room.revision)
    events = room.view(room.host_token)['events']
    gameplay = [event for event in events if 'summary' in event]
    assert len(gameplay) >= 6
    assert [event['revision'] for event in gameplay] == sorted(event['revision'] for event in gameplay)
    bots = [event for event in gameplay if event['bot']]
    assert bots and all(event['category'] == 'build' for event in bots)
    assert any(event['summary'] == 'Placed a starting settlement.' for event in bots)
    assert all(event['details'] for event in bots)
    assert room.view(room.host_token)['event_log_version'] == 1


def test_private_cards_never_leak_into_action_log_or_reports():
    game = SeafarersGame('new-shores', 3, seed=42)
    before = game.view(0)
    after = deepcopy(before)
    after['you']['new_development_cards'] = ['MONOPOLY']
    bought = action_description(before, {'type': 'buy_development'}, after)
    assert 'MONOPOLY' not in str(bought)
    discarded = action_description(before, {'type': 'discard', 'resources': {'ORE': 4}}, after)
    assert discarded['summary'] == 'Discarded 4 cards.'
    assert 'ORE' not in str(discarded)
    spy = action_description(before, {'type': 'play_progress', 'card': 'SPY', 'cards': ['BISHOP'], 'take': 'CRANE'}, after)
    assert 'Spy' in spy['summary']
    assert 'BISHOP' not in str(spy) and 'CRANE' not in str(spy)
    stolen = action_description(before, {'type': 'steal', 'victim': 1, 'resource': 'ORE'}, after)
    assert stolen['summary'] == 'Stole a card from Player 2.'
    assert 'ORE' not in str(stolen)


def test_trade_log_preserves_terms_after_offer_is_cleared():
    game = SeafarersGame('new-shores', 3, seed=42)
    before = game.view(0)
    before['pending_trade'] = {'from': 1, 'to': 0, 'give': {'WOOL': 2}, 'receive': {'GRAIN': 1}}
    after = deepcopy(before)
    after['pending_trade'] = None
    event = action_description(before, {'type': 'accept_trade', 'id': 1}, after)
    assert event['summary'] == 'Accepted the trade.'
    assert event['details'] == ['Player 2 gives 2 wool; Player 1 gives 1 grain.']


def test_public_vp_tracks_longest_road_transfer_for_both_players():
    game = SeafarersGame('new-shores', 3, seed=42)
    game.longest_route_owner = 0
    before = game.view(0)
    game.longest_route_owner = 1
    after = game.view(0)
    event = action_description(before, {'type': 'build_route', 'kind': 'ROAD'}, after)
    assert event['vp_changes'] == [
        {'player': 0, 'delta': -2, 'before': 2, 'after': 0, 'sources': [{'source': 'Longest Road', 'delta': -2}]},
        {'player': 1, 'delta': 2, 'before': 0, 'after': 2, 'sources': [{'source': 'Longest Road', 'delta': 2}]},
    ]


def test_public_vp_logs_buildings_islands_and_army_even_when_net_zero():
    from catan_engine.model import Building, BuildingKind

    game = SeafarersGame('new-shores', 3, seed=42)
    vertex = next(iter(game.board.vertices))
    game.board.buildings[vertex] = Building(0, BuildingKind.SETTLEMENT)
    game.longest_route_owner = 0
    before = game.view(0)
    game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.players[0].island_points += 1
    game.longest_route_owner = None
    game.largest_army_owner = 1
    event = action_description(before, {'type': 'build_city', 'vertex': vertex}, game.view(0))
    assert event['vp_changes'][0] == {'player': 0, 'delta': 0, 'before': 3, 'after': 3, 'sources': [
        {'source': 'Buildings', 'delta': 1}, {'source': 'New island bonus', 'delta': 1},
        {'source': 'Longest Road', 'delta': -2},
    ]}
    assert event['vp_changes'][1]['sources'] == [{'source': 'Largest Army', 'delta': 2}]


def test_vp_card_acquisition_and_winning_reveal_never_create_score_log():
    game = SeafarersGame('new-shores', 3, seed=42)
    before = game.view(0)
    game.players[0].new_development.append('VICTORY_POINT')
    assert game.view(0)['players'][0]['score'] == 1
    event = action_description(before, {'type': 'buy_development'}, game.view(0))
    assert event['vp_changes'] == []
    assert 'VICTORY_POINT' not in str(event)
    for perspective in range(3):
        before = game.view(perspective)
        game.winner = 0
        after = game.view(perspective)
        assert action_description(before, {'type': 'end_turn'}, after)['vp_changes'] == []
        game.winner = None
    # Public gains report public totals, even if the actor has private VP cards.
    before = game.view(0)
    game.longest_route_owner = 0
    change = action_description(before, {'type': 'build_route'}, game.view(0))['vp_changes'][0]
    assert change['before'] == 0 and change['after'] == 2


def test_room_records_public_vp_and_keeps_it_identical_for_other_seats():
    room = Room('SCORE', 'new-shores', 3, 'Host', seed=42)
    guest, _ = room.join('Friend')
    room.fill_bots(room.host_token, room.revision)
    for token in (room.host_token, guest):
        room.configure(token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    action = room.game.view(0)['legal_actions'][0]
    room.act(room.host_token, action, room.revision)
    event = room.events[-1]
    assert event['vp_changes'][0]['sources'] == [{'source': 'Buildings', 'delta': 1}]
    assert room.view(guest)['events'] == room.view(room.host_token)['events']


def test_animation_cues_only_include_public_action_fields():
    from catan_engine.seafarers_logging import public_action_cue

    assert public_action_cue({'type': 'play_progress', 'card': 'SPY', 'cards': ['BISHOP'], 'take': 'CRANE', 'player': 1}) == {
        'type': 'play_progress', 'card': 'SPY', 'targets': []}
    assert public_action_cue({'type': 'buy_development', 'card': 'VICTORY_POINT'}) == {'type': 'buy_development', 'targets': []}
    assert public_action_cue({'type': 'discard', 'resources': {'ORE': 4}}) == {'type': 'discard', 'targets': []}
    assert public_action_cue({'type': 'steal', 'resource': 'ORE', 'victim': 1}) == {'type': 'steal', 'targets': []}
    assert public_action_cue({'type': 'move_ship', 'from_edge': 'e1', 'to_edge': 'e2'}) == {
        'type': 'move_ship', 'targets': [{'kind': 'edge', 'id': 'e1'}, {'kind': 'edge', 'id': 'e2'}]}


def test_map_delta_tracks_move_upgrade_and_token_departure_without_private_state():
    from catan_engine.seafarers_logging import public_map_changes
    before = {'routes': {'e1': {'owner': 0, 'kind': 'SHIP'}},
              'buildings': {'v1': {'owner': 1, 'kind': 'SETTLEMENT'}},
              'robber_hex': 'h1', 'you': {'secret': 'PRIVATE'}}
    after = {'routes': {'e2': {'owner': 0, 'kind': 'SHIP', 'secret': 'PRIVATE'}},
             'buildings': {'v1': {'owner': 1, 'kind': 'CITY'}},
             'robber_hex': 'h2', 'you': {'secret': 'ALSO_PRIVATE'}}
    changes = public_map_changes(before, after)
    assert changes == [
        {'entity': 'route', 'kind': 'edge', 'id': 'e1', 'before': {'owner': 0, 'kind': 'SHIP'}, 'after': None},
        {'entity': 'route', 'kind': 'edge', 'id': 'e2', 'before': None, 'after': {'owner': 0, 'kind': 'SHIP'}},
        {'entity': 'building', 'kind': 'vertex', 'id': 'v1', 'before': {'owner': 1, 'kind': 'SETTLEMENT'}, 'after': {'owner': 1, 'kind': 'CITY'}},
        {'entity': 'robber', 'kind': 'hex', 'id': 'h1', 'before': {}, 'after': None},
        {'entity': 'robber', 'kind': 'hex', 'id': 'h2', 'before': None, 'after': {}},
    ]
    after['routes']['e2']['owner'] = 2
    assert changes[1]['after']['owner'] == 0, 'event values do not alias future state'
    assert 'PRIVATE' not in str(changes)


def test_map_delta_covers_ck_effects_and_only_revealed_fog():
    from catan_engine.seafarers_logging import public_map_changes
    before = {'knights': {'v1': {'owner': 0, 'level': 'BASIC', 'active': False}},
              'buildings': {'v2': {'owner': 1, 'kind': 'CITY'}}, 'walls': ['v2'],
              'metropolis_tracks': {}, 'merchant': None,
              'layout': {'hexes': {'h1': {'terrain': 'hidden', 'number': None},
                                   'h2': {'terrain': 'hidden', 'number': None}}}}
    after = deepcopy(before)
    after['knights']['v1'].update(active=True, level='STRONG')
    after['walls'] = []
    after['metropolis_tracks']['v2'] = 'science'
    after['merchant'] = {'hex': 'h3', 'owner': 0, 'resource': 'WOOL'}
    after['layout']['hexes']['h1'].update(terrain='gold', number=8)
    delta = public_map_changes(before, after)
    assert {c['entity'] for c in delta} == {'knight', 'wall', 'metropolis', 'merchant', 'tile'}
    tile = next(c for c in delta if c['entity'] == 'tile')
    assert tile['before'] == {'terrain': 'hidden', 'number': None}
    assert tile['after'] == {'terrain': 'gold', 'number': 8}
    assert 'h2' not in str(delta)
    assert public_map_changes(after, after) == []


def test_real_room_map_delta_is_shared_and_exported_with_existing_events():
    room = Room('MAPS', 'oceania', 3, 'Host', seed=42)
    guest, _ = room.join('Friend')
    room.fill_bots(room.host_token, room.revision)
    for token in (room.host_token, guest):
        room.configure(token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    action = room.game.view(0)['legal_actions'][0]
    room.act(room.host_token, action, room.revision)
    event = room.events[-1]
    assert event['map_changes'] == [{'entity': 'building', 'kind': 'vertex', 'id': action['vertex'],
                                     'before': None, 'after': {'owner': 0, 'kind': 'SETTLEMENT'}}]
    assert room.view(guest)['events'] == room.view(room.host_token)['events']
    assert room.report(room.host_token)['events'] == room.view(room.host_token)['events']


def test_level_three_abilities_log_once_for_regular_and_crane_improvements():
    for track, ability in [("SCIENCE", "Aqueduct"), ("TRADE", "Trading House"), ("POLITICS", "Fortress")]:
        for action in [{"type": "improve_city", "track": track}, {"type": "play_progress", "card": "CRANE", "track": track}]:
            before = {"players": [{"id": 0, "improvements": {track: 2}}]}
            after = {"players": [{"id": 0, "improvements": {track: 3}}]}
            event = action_description(before, action, after)
            assert event["improvement_changes"] == [{"player": 0, "track": track, "before": 2, "after": 3, "ability": ability}]
            assert any(f"unlocked {ability}" in line for line in event["details"])
            unchanged = action_description(after, {"type": "end_turn"}, after)
            assert unchanged["improvement_changes"] == []
            higher = {"players": [{"id": 0, "improvements": {track: 4}}]}
            assert action_description(after, action, higher)["improvement_changes"][0]["ability"] is None
