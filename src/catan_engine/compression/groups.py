"""Field groups and readable names for the flat state fields (``state_tokens.Layout.flat_names``).

Every flat field belongs to exactly one group; the first matching rule wins:

1. **mode-specific**: C&K knights and progress slots, and fields that only Seafarers or C&K use
   (commodities, fleets, improvements, barbarians, knights, metropolises, walls, merchant,
   islands, pirate, gold);
2. **routes**: roads, ships, longest road/route;
3. **hexes**: every ``hex.*`` field (terrain, numbers, robber, who is on its corners);
4. **buildings**: every ``bld.*`` slot (own and opponents' settlements and cities);
5. **own player**: ``player.r0.*`` and the private ``hand.*`` token;
6. **opponents**: ``player.r1..r3.*`` (public facts only);
7. **global**: ``global.*`` (round, bank, decks, mode flags).

Builder-56 features (Base) have their own grouping (``B56_GROUPS``).
"""
from __future__ import annotations

import re

GROUPS = ("own player", "opponents", "hexes", "buildings", "routes", "global", "mode-specific")
MODE_FIELD = re.compile(
    r"^(com_|fleet_|improve_|barbarian_|progress_|track_|card_|metropolis|kind_metropolis$|kind_knight$|knight_|"
    r"knights|defender|score_defender$|score_progress$|score_merchant$|score_island$|has_merchant$|merchant|"
    r"walls?$|island|settled_islands$|bonus_points$|pirate$|terrain_gold$|pips_gold$|bank_(cloth|paper|coin)$|"
    r"mode_|metropolises)")
ROUTE_FIELD = re.compile(r"^(roads|ships|longest_route|has_longest_route|score_longest_route)$")


def split_name(name: str) -> tuple[str, str]:
    """('player.r1', 'public_vp') from 'player.r1.public_vp'; ('hand', 'res_ore') from 'hand.res_ore'."""
    slot, _, field = name.rpartition(".")
    return slot, field


def group_of(name: str) -> str:
    slot, field = split_name(name)
    head = slot.split(".", 1)[0]
    if head in ("knt", "progress") or MODE_FIELD.match(field):
        return "mode-specific"
    if ROUTE_FIELD.match(field):
        return "routes"
    if head == "hex":
        return "hexes"
    if head == "bld":
        return "buildings"
    if slot in ("player.r0", "hand"):
        return "own player"
    if head == "player":
        return "opponents"
    if head == "global":
        return "global"
    raise ValueError(f"no group for field {name!r}")


B56_GROUPS = {
    "VP and awards": ("vp", "vp_needed", "leader_vp", "vp_margin", "route_length", "route_margin", "route_award",
                      "knights", "army_margin", "army_award", "development_cards"),
    "production": ("income_total", "income_margin", "income_variety", "robber_cost")
                  + tuple(f"income_{r}" for r in ("brick", "lumber", "wool", "grain", "ore"))
                  + tuple(f"income_margin_{r}" for r in ("brick", "lumber", "wool", "grain", "ore")),
    "expansion": ("expansion_sites", "expansion_now", "expansion_best_pips", "expansion_quality",
                  "settlements_left", "cities_left"),
    "hand and affordability": ("hand_size", "opponent_hand_max", "discard_risk", "own_turn")
                              + tuple(f"hand_{r}" for r in ("brick", "lumber", "wool", "grain", "ore"))
                              + tuple(f"{a}_{b}" for b in ("road", "settlement", "city", "development")
                                      for a in ("dead", "afford"))
                              + ("pair_lumber_brick", "pair_ore_grain", "pair_wool_grain"),
    "ports": tuple(f"port_{r}" for r in ("brick", "lumber", "wool", "grain", "ore")),
}
_B56_GROUP_OF = {name: group for group, names in B56_GROUPS.items() for name in names}


def b56_group_of(name: str) -> str:
    return _B56_GROUP_OF[name]


def groups_for(names: list[str], feature_set: str) -> dict[str, list[int]]:
    """{group: column indices}, groups in a fixed order, empty groups left out."""
    of = b56_group_of if feature_set == "b56" else group_of
    order = list(B56_GROUPS) if feature_set == "b56" else list(GROUPS)
    out: dict[str, list[int]] = {g: [] for g in order}
    for j, name in enumerate(names):
        out[of(name)].append(j)
    return {g: cols for g, cols in out.items() if cols}


def pretty(name: str) -> str:
    """A short readable label: 'own true_vp', 'opp1 public_vp', 'hex h_q2_r4 pips', 'own bld#3 pips_ore'."""
    if "." not in name:
        return name
    slot, field = split_name(name)
    parts = slot.split(".")
    if parts[0] == "hand":
        return f"own {field}"
    if parts[0] == "player":
        r = int(parts[1][1:])
        return f"{'own' if r == 0 else f'opp{r}'} {field}"
    if parts[0] in ("bld", "knt"):
        r = int(parts[1][1:])
        kind = "buildings" if parts[0] == "bld" else "knights"
        which = "all" if parts[2] == "all" else f"#{int(parts[2])}"
        return f"{'own' if r == 0 else f'opp{r}'} {kind}[{which}] {field}"
    if parts[0] == "hex":
        return f"hexes[all] {field}" if parts[1] == "all" else f"hex {parts[1]} {field}"
    if parts[0] == "global":
        return field
    return f"{slot} {field}"


def pooled_name(name: str) -> str:
    """'bld.r0.03.pips_ore' -> 'bld.r0.all.pips_ore'; 'hex.h_q2_r4.pips' -> 'hex.all.pips'; others unchanged."""
    slot, field = split_name(name)
    parts = slot.split(".")
    if parts[0] in ("bld", "knt"):
        return f"{parts[0]}.{parts[1]}.all.{field}"
    if parts[0] == "hex":
        return f"hex.all.{field}"
    return name


def pool_columns(names: list[str]) -> tuple[list[str], list[list[int]]]:
    """Pooled field names (slot-free: building fields summed per owner, hex fields summed over hexes)
    and, per pooled field, the flat columns it sums."""
    out: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        out.setdefault(pooled_name(name), []).append(j)
    return list(out), list(out.values())


def pool(X, names: list[str]):
    """The pooled feature matrix (float32) and its names."""
    import numpy as np
    pooled, columns = pool_columns(names)
    out = np.empty((len(X), len(pooled)), dtype=np.float32)
    for i, cols in enumerate(columns):
        out[:, i] = X[:, cols].sum(axis=1, dtype=np.float32) if len(cols) > 1 else X[:, cols[0]]
    return out, pooled
