"""Five/six-player Seafarers layouts from the 2025 extension, pp.4–7.

Coordinates are (pointy row, half-column). Harbor sides run clockwise from SE.
The extra frame sea cells are excluded from the printed tile inventories.
"""
from __future__ import annotations

import random
from collections import Counter

from .model import Resource, Terrain
from .seafarers_maps import Scenario, _assemble_custom, _islands

T, P, W, H, M, D, G = (Terrain.FOREST, Terrain.PASTURE, Terrain.FIELDS,
                       Terrain.HILLS, Terrain.MOUNTAINS, Terrain.DESERT, Terrain.GOLD)

# Counterclockwise from the upper-left corner, then inward; deserts are skipped.
MAIN_SPIRAL = ((0,6),(1,5),(2,4),(3,3),(4,4),(5,5),(6,6),(6,8),
               (6,10),(5,11),(4,12),(3,13),(2,12),(1,11),(0,10),(0,8),
               (1,7),(2,6),(3,5),(4,6),(5,7),(5,9),(4,10),(3,11),(2,10),(1,9),
               (2,8),(3,7),(4,8),(3,9))
MAIN_TERRAINS = (T,) * 6 + (P,) * 6 + (W,) * 6 + (H,) * 5 + (M,) * 5 + (D,) * 2
# Extension discs A–Y, Za, Zb, Zc (not the base game's eighteen discs).
MAIN_NUMBERS = (2,5,4,6,3,9,8,11,11,10,6,3,8,4,8,10,11,12,10,5,4,9,5,9,12,3,2,6)


def new_shores_main(terrains: list[Terrain]) -> dict[tuple[int, int], tuple[Terrain, int | None]]:
    """Build/validate a variable main island, also used when importing a save."""
    if Counter(terrains) != Counter(MAIN_TERRAINS):
        raise ValueError("extended New Shores terrain pool differs from scenario")
    numbers = iter(MAIN_NUMBERS)
    return {pos: (terrain, None if terrain is D else next(numbers))
            for pos, terrain in zip(MAIN_SPIRAL, terrains)}


def _frame(wider: bool = False) -> set[tuple[int, int]]:
    lengths = (8,9,10,9,10,9,8) if wider else (7,8,9,8,9,8,7)
    return {(q, start + 2*i) for q, (start, length) in
            enumerate(zip((2,1,0,1,0,1,2), lengths)) for i in range(length)}


def _new_shores(players: int, seed: int | None) -> Scenario:
    terrains = list(MAIN_TERRAINS)
    random.Random(seed).shuffle(terrains)
    specs = new_shores_main(terrains)
    specs.update({(0,2):(G,9), (0,14):(M,6), (1,1):(M,11), (2,0):(P,8),
                  (2,16):(H,12), (4,0):(H,4), (4,16):(W,3), (5,1):(T,2),
                  (6,2):(G,5), (6,14):(G,10)})
    return _assemble_custom("new-shores", "Heading for New Shores", players, seed, _frame(), specs,
        _islands(specs, "new-shores"), start_regions=frozenset({"main"}), target_score=14,
        bonus_points=2, port_count=11, port_regions=frozenset({"main"}), pirate_position=(3,17),
        frame_positions={(3,-1),(3,17)}, pointy=True, extra_port_resources=(Resource.WOOL,), sea_ring=True,
        port_anchors=((0,8,4),(1,5,3),(1,11,4),(2,4,2),(2,12,5),(3,3,1),
                      (3,13,0),(5,5,1),(5,11,5),(6,8,1),(6,10,0)))


def _six_islands(players: int, seed: int | None) -> Scenario:
    rows = [
        (0,2,P,12),(0,4,M,4),(0,8,T,6),(0,12,M,9),(0,14,P,6),
        (1,1,T,8),(1,3,M,10),(1,7,M,11),(1,9,H,10),(1,13,W,3),(1,15,H,10),
        (2,0,H,11),(2,2,W,9),(2,6,P,3),(2,8,T,4),(2,14,T,4),
        (4,2,H,4),(4,8,P,8),(4,10,T,10),(4,14,T,5),(4,16,W,6),
        (5,1,T,9),(5,3,W,12),(5,7,W,5),(5,9,M,3),(5,13,H,8),(5,15,P,9),
        (6,2,P,5),(6,4,M,6),(6,8,P,2),(6,12,H,5),(6,14,W,2),
    ]
    specs = {(q,r):(terrain,number) for q,r,terrain,number in rows}
    regions = _islands(specs, "four-islands")
    scenario = _assemble_custom("four-islands", "The Six Islands", players, seed, _frame(), specs,
        regions, start_regions=frozenset(regions), target_score=13, bonus_points=2,
        port_count=11, port_regions=frozenset(regions), pirate_position=(3,-1),
        frame_positions={(3,-1),(3,17)}, pointy=True, extra_port_resources=(Resource.WOOL,), sea_ring=True,
        port_anchors=((0,4,3),(0,8,4),(0,14,4),(1,3,0),(2,2,1),(1,13,1),
                      (5,1,2),(6,4,4),(5,7,1),(6,12,1),(5,15,5)))
    scenario.board.robber_hex = "h_q0_r2"
    return scenario


def _fog_islands(players: int, seed: int | None) -> Scenario:
    rows = [
        (0,2,T,10),(0,12,T,9),(0,14,W,2),
        (1,1,P,6),(1,13,W,5),(1,15,M,12),
        (2,0,W,12),(2,2,H,4),(2,14,P,4),(2,16,H,8),
        (3,1,M,11),(3,3,P,5),(3,13,T,6),(3,15,P,3),
        (4,0,W,6),(4,2,T,3),(4,14,M,9),(4,16,W,4),
        (5,1,H,9),(5,3,P,8),(5,15,H,10),
        (6,2,H,11),(6,4,M,10),(6,14,T,8),
    ]
    specs = {(q,r):(terrain,number) for q,r,terrain,number in rows}
    regions = {"west": {pos for pos in specs if pos[1] <= 4},
               "east": {pos for pos in specs if pos[1] >= 12}}
    fog = {(0,6),(0,8),(1,5),(1,7),(1,9),(2,6),(2,8),(2,10),(3,7),(3,9),
           (4,6),(4,8),(4,10),(5,7),(5,9),(5,11),(6,8),(6,10)}
    scenario = _assemble_custom("fog-islands", "The Fog Islands", players, seed, _frame(), specs,
        regions, start_regions=frozenset(regions), target_score=12, bonus_points=0,
        port_count=11, port_regions=frozenset(regions), pirate_position=(7,9),
        frame_positions={(3,-1),(3,17),(7,9)}, pointy=True, extra_port_resources=(Resource.WOOL,), sea_ring=True,
        fog_positions=fog, fog_terrains=(Terrain.SEA,)*3+(G,)*3+(H,)*2+(T,)*2+(P,)*2+(W,)*2+(M,)*3+(D,),
        fog_numbers=(2,2,3,3,4,5,5,6,8,9,10,11,11,12),
        port_anchors=((1,1,3),(2,2,5),(3,1,2),(5,1,2),(6,4,4),
                      (0,12,4),(1,13,1),(2,16,4),(4,16,4),(4,16,0),(5,15,2)))
    scenario.board.robber_hex = "h_q2_r0"
    return scenario


def _through_desert(players: int, seed: int | None) -> Scenario:
    rows = [
        (0,2,G,4),(0,4,M,6),(0,6,H,11),(0,10,T,12),(0,12,W,5),(0,14,M,3),(0,16,H,6),
        (1,1,T,5),(1,3,P,2),(1,5,D,None),(1,7,D,None),(1,9,D,None),(1,11,D,None),(1,13,D,None),
        (2,6,W,2),(2,8,T,8),(2,10,P,9),(2,12,T,10),(2,18,G,10),
        (3,1,M,4),(3,3,T,5),(3,5,W,10),(3,7,H,5),(3,9,P,10),(3,11,T,4),(3,13,H,8),
        (4,0,P,12),(4,2,W,3),(4,4,H,12),(4,6,M,6),(4,8,H,11),(4,10,M,3),(4,12,W,9),(4,18,M,8),
        (5,1,H,9),(5,3,M,11),(5,15,P,11),(5,17,T,3),
        (6,2,P,6),(6,6,P,8),(6,8,W,2),(6,12,G,4),(6,16,W,9),
    ]
    specs = {(q,r):(terrain,number) for q,r,terrain,number in rows}
    foreign = {"foreign-west": {(0,2),(0,4),(0,6),(1,1),(1,3)},
               "foreign-east": {(0,10),(0,12),(0,14),(0,16)},
               "small-east": {(2,18)}, "small-southeast": {(4,18),(5,15),(5,17),(6,16)},
               "small-south": {(6,12)}, "small-southwest": {(6,6),(6,8)}}
    regions = {"main": set(specs) - set().union(*foreign.values()), **foreign}
    return _assemble_custom("through-the-desert", "Through the Desert", players, seed, _frame(True), specs,
        regions, start_regions=frozenset({"main"}), target_score=14, bonus_points=2,
        port_count=11, port_regions=frozenset({"main"}), pirate_position=(6,14),
        frame_positions={(3,-1),(3,19)}, pointy=True, extra_port_resources=(Resource.WOOL,), sea_ring=True,
        port_anchors=((3,1,3),(3,5,3),(2,12,5),(3,13,0),(4,12,1),(4,8,1),
                      (4,4,0),(5,3,0),(6,2,1),(5,1,2),(4,0,3)))


def build_extended_scenario(scenario_id: str, players: int, seed: int | None) -> Scenario:
    return {"new-shores": _new_shores, "four-islands": _six_islands,
            "fog-islands": _fog_islands, "through-the-desert": _through_desert}[scenario_id](players, seed)
