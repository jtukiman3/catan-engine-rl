"""Independent checks against the official Seafarers scenario component lists."""

from collections import Counter

import pytest

from catan_engine.model import Resource, Terrain


# Seafarers 2021 rulebook, printed pages 8 and 11. These expectations are
# transcribed from the component tables, not generated from the map module.
@pytest.mark.parametrize("scenario,players,terrain_counts,token_counts,ports,target", [
    ("new-shores", 3,
     {"SEA": 13, "GOLD": 2, "FIELDS": 4, "HILLS": 4, "MOUNTAINS": 4, "PASTURE": 5, "FOREST": 3},
     {2: 1, 3: 2, 4: 3, 5: 3, 6: 2, 8: 3, 9: 2, 10: 3, 11: 2, 12: 1}, 8, 14),
    ("new-shores", 4,
     {"SEA": 14, "DESERT": 1, "GOLD": 2, "FIELDS": 5, "HILLS": 5, "MOUNTAINS": 5, "PASTURE": 5, "FOREST": 5},
     {2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 1}, 9, 14),
    ("four-islands", 3,
     {"SEA": 15, "FIELDS": 4, "HILLS": 4, "MOUNTAINS": 4, "PASTURE": 4, "FOREST": 4},
     {2: 1, 3: 2, 4: 2, 5: 3, 6: 2, 8: 2, 9: 3, 10: 2, 11: 2, 12: 1}, 9, 13),
    ("four-islands", 4,
     {"SEA": 12, "FIELDS": 5, "HILLS": 4, "MOUNTAINS": 4, "PASTURE": 5, "FOREST": 5},
     {2: 1, 3: 2, 4: 3, 5: 3, 6: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 1}, 9, 13),
])
def test_official_map_component_lists(scenario, players, terrain_counts, token_counts, ports, target):
    from catan_engine.seafarers_maps import build_scenario

    result = build_scenario(scenario, players, seed=7)
    board = result.board
    # The two complete sea areas printed on the frame, and the open sea ring
    # around the map, are playable but are not loose tiles in the rulebook's
    # component inventory.
    frame_ids = set(result.layout["frame_hex_ids"])
    assert {"h_q3_r-1", "h_q3_r13" if scenario == "new-shores" and players == 4 else "h_q3_r11"} <= frame_ids
    assert all(board.hexes[hid].terrain is Terrain.SEA for hid in frame_ids)
    assert Counter(h.terrain.name for h in board.hexes.values() if h.id not in frame_ids) == terrain_counts
    assert Counter(h.number for h in board.hexes.values() if h.number is not None) == token_counts
    assert len(result.ports) == ports
    assert Counter(p.resource for p in result.ports if p.resource is not None) == Counter(Resource)
    assert all(p.ratio == (3 if p.resource is None else 2) for p in result.ports)
    assert result.target_score == target
    assert result.bonus_points == 2
    assert board.hexes[board.pirate_hex].terrain is Terrain.SEA
    assert board.pirate_hex == (
        "h_q3_r5" if scenario == "four-islands" and players == 3
        else "h_q3_r13" if scenario == "new-shores" and players == 4
        else "h_q3_r11"
    )
    if scenario == "new-shores" and players == 4:
        assert board.hexes[board.robber_hex].terrain is Terrain.DESERT
    else:
        assert board.hexes[board.robber_hex].number == 12


@pytest.mark.parametrize("scenario,players", [(s, p) for s in ("new-shores", "four-islands") for p in (3, 4)])
def test_map_islands_and_port_locations_are_physically_consistent(scenario, players):
    from catan_engine.seafarers_maps import build_scenario

    result = build_scenario(scenario, players, seed=7)
    board = result.board
    remaining = {h.id for h in board.hexes.values() if h.terrain is not Terrain.SEA}
    sizes = []
    while remaining:
        queue = [remaining.pop()]
        size = 0
        while queue:
            current = board.hexes[queue.pop()]
            size += 1
            neighbors = {hid for hid in remaining
                         if len(set(current.vertices) & set(board.hexes[hid].vertices)) == 2}
            remaining -= neighbors
            queue.extend(neighbors)
        sizes.append(size)
    assert len(sizes) == 4
    if scenario == "new-shores":
        assert sorted(sizes) == ([2, 2, 4, 14] if players == 3 else [2, 2, 5, 19])
    else:
        assert sorted(sizes) == ([4, 4, 6, 6] if players == 3 else [4, 4, 7, 8])
    used_port_vertices = set()
    for port in result.ports:
        assert len(port.vertices) == 2
        assert not used_port_vertices.intersection(port.vertices)
        used_port_vertices.update(port.vertices)
        assert any(set(port.vertices) == {edge.a, edge.b} for edge in board.edges.values())
        assert any(h.terrain is not Terrain.SEA and set(port.vertices) <= set(h.vertices)
                   for h in board.hexes.values())
    assert set(board.vertices) == set(result.layout["vertices"])
    assert set(board.hexes) == set(result.layout["hexes"])
