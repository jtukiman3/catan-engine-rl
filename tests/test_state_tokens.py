"""state_tokens: one seat's view -> entity tokens + flat vector, leak-free and owner-relative, in every mode."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from catan_engine import state_tokens as st
from catan_engine.headless import make_env
from catan_engine.rl import RandomPolicy

MODES = {"base": ("base", 3, False), "ck": ("base", 4, True),
         "seafarers": ("new-shores", 4, False), "combined": ("new-shores", 4, True)}


def _midgame(scenario, players, ck, *, seed=3, steps=300):
    """A weighted-random game advanced ``steps`` decisions, then to the next turn start (phase roll)."""
    env = make_env(scenario, players, cities_knights=ck, domestic_trade=False, max_steps=20000)
    env.reset(seed=seed)
    policies = [RandomPolicy(seed * 10 + i, favor_building=True) for i in range(players)]
    count = 0
    while env.actor is not None and (count < steps or env.game.phase != "roll"):
        actor = env.actor
        env.step(actor, policies[actor].choose_action(env.observe(actor)))
        count += 1
    assert env.actor is not None, "game ended before the probe position; pick another seed"
    return env


@pytest.fixture(scope="module", params=list(MODES))
def mode_env(request):
    scenario, players, ck = MODES[request.param]
    env = _midgame(scenario, players, ck)
    if ck:
        # Weighted-random play rarely builds knights: place some (public pieces) on empty land vertices.
        from catan_engine.model import Knight, KnightLevel
        game = env.game
        taken = set(game.board.buildings) | set(game.board.knights)
        land = {v for h in game.board.hexes.values() if h.terrain.name != "SEA" for v in h.vertices}
        free = sorted(land - taken)
        for i, (seat, level, active) in enumerate([(0, KnightLevel.BASIC, True), (1, KnightLevel.MIGHTY, True),
                                                   (1, KnightLevel.STRONG, False), (3, KnightLevel.BASIC, False)]):
            game.board.knights[free[i * 7]] = Knight(seat, level, active)
    return request.param, env


def test_field_table_is_complete_and_unique():
    for kind, names in st.FIELD_NAMES.items():
        assert len(names) == len(set(names)), kind
        assert all(doc for _, doc in st.FIELDS[kind]), kind
        assert len(names) <= st.FEATURE_WIDTH
    assert set(st.TYPES[1:]) == set(st.FIELDS)


def test_encoding_shapes_and_flat_agree(mode_env):
    mode, env = mode_env
    players = env.players
    for seat in range(players):
        view = env.observe(seat)["view"]
        layout = st.Layout.from_view(view)
        enc = st.encode_view(view, layout)
        T = layout.max_tokens
        assert enc.tokens.shape == (T, st.FEATURE_WIDTH) and enc.flat.shape == (layout.flat_width,)
        assert len(layout.flat_names) == len(set(layout.flat_names)) == layout.flat_width
        assert np.all(np.isfinite(enc.tokens))
        assert np.array_equal(enc.mask, enc.types > 0) and np.array_equal(enc.mask, enc.slots >= 0)
        assert not enc.tokens[~enc.mask].any()
        # tokens are packed in slot order, one hex/player/hand/global token each
        used = enc.slots[enc.mask]
        assert np.all(np.diff(used) > 0)
        kinds = [st.TYPES[t] for t in enc.types[enc.mask]]
        assert kinds.count("hex") == len(layout.hex_ids) and kinds.count("player") == players
        assert kinds.count("hand") == 1 and kinds.count("global") == 1
        assert kinds.count("progress") == (1 if mode in ("ck", "combined") else 0)
        n_buildings = len(view["buildings"]) + len(view.get("knights") or {})
        assert kinds.count("building") == n_buildings > 0
        assert np.array_equal(st.flat_from_tokens(layout, enc.tokens[None], enc.slots[None])[0], enc.flat)
        g = st.FIELD_INDEX["global"]
        glob = enc.tokens[list(kinds).index("global")]
        assert glob[g["mode_ck"]] == (mode in ("ck", "combined"))
        assert glob[g["mode_seafarers"]] == (mode in ("seafarers", "combined"))
        assert glob[g["phase_roll"]] == 1
        if mode in ("seafarers", "combined"):
            assert any(view["layout"]["hexes"][h]["terrain"] == "sea" for h in layout.hex_ids)
        else:
            assert all(view["layout"]["hexes"][h]["terrain"] != "sea" for h in layout.hex_ids)


def _token(enc, kind, predicate=lambda row: True):
    rows = [enc.tokens[i] for i in np.flatnonzero(enc.mask) if st.TYPES[enc.types[i]] == kind and predicate(enc.tokens[i])]
    return rows


def test_owners_are_relative_to_the_observer(mode_env):
    _, env = mode_env
    n = env.players
    order = env.observe(0)["view"]["turn_order"]
    b = st.FIELD_INDEX["building"]
    p = st.FIELD_INDEX["player"]
    for me in range(n):
        view = env.observe(me)["view"]
        layout = st.Layout.from_view(view)
        enc = st.encode_view(view, layout)
        for seat in range(n):
            r = (order.index(seat) - order.index(me)) % n
            owned = sum(1 for o in view["buildings"].values() if o["owner"] == seat) + \
                sum(1 for o in (view.get("knights") or {}).values() if o["owner"] == seat)
            got = _token(enc, "building", lambda row: row[b[f"owner_r{r}"]] == 1)
            assert len(got) == owned
            # canonical flat slots of r hold exactly r's pieces
            present = [i for i, name in enumerate(layout.flat_names)
                       if name.endswith(".present") and (name.startswith(f"bld.r{r}.") or name.startswith(f"knt.r{r}."))]
            assert enc.flat[present].sum() == owned
            player = _token(enc, "player", lambda row: row[p[f"rel_r{r}"]] == 1)
            assert len(player) == 1
            assert player[0][p["public_vp"]] == view["players"][seat]["visible_score"]
            assert player[0][p["current"]] == (view["current_player"] == seat)
        # the observer is r0 and its buildings are owner_r0
        mine = sum(1 for o in view["buildings"].values() if o["owner"] == me)
        assert len(_token(enc, "building", lambda row: row[b["kind_knight"]] == 0 and row[b["owner_r0"]] == 1)) == mine
        # hex corner counts are the same board seen from another seat: totals agree
        h = st.FIELD_INDEX["hex"]
        totals = sum(row[h[f"settlements_r{r}"]] + row[h[f"cities_r{r}"]] for row in _token(enc, "hex")
                     for r in range(st.MAX_PLAYERS))
        if me == 0:
            reference = totals
        assert totals == reference


def test_rotating_the_observer_permutes_relative_owners(mode_env):
    """Seat s's r1 pieces are seat (s+1)'s r0 pieces: same vertices, same fields apart from the owner bits."""
    _, env = mode_env
    n = env.players
    b = st.FIELD_INDEX["building"]
    owner_cols = [b[f"owner_r{r}"] for r in range(st.MAX_PLAYERS)]
    order = env.observe(0)["view"]["turn_order"]

    def pieces(seat, r):
        view = env.observe(seat)["view"]
        enc = st.encode_view(view, st.Layout.from_view(view))
        rows = _token(enc, "building", lambda row: row[b[f"owner_r{r}"]] == 1)
        return sorted(tuple(np.delete(row, owner_cols)) for row in rows)

    for i, me in enumerate(order):
        nxt = order[(i + 1) % n]
        assert pieces(me, 1) == pieces(nxt, 0)


def test_opponent_hidden_information_does_not_change_the_encoding(mode_env):
    mode, env = mode_env
    n = env.players
    me = 0
    view = env.observe(me)["view"]
    layout = st.Layout.from_view(view)
    before = st.encode_view(view, layout)
    changed = copy.deepcopy(env)
    for seat in range(1, n):
        player = changed.game.players[seat]
        # same public card counts, different hidden contents
        total = sum(player.resources.values())
        for r in player.resources:
            player.resources[r] = 0
        first = next(iter(player.resources))
        player.resources[first] = total
        if mode in ("ck", "combined"):
            commodities = sum(player.commodities.values())
            for c in player.commodities:
                player.commodities[c] = 0
            player.commodities[next(iter(player.commodities))] = commodities
            player.progress_cards[:] = ["SPY"] * len(player.progress_cards)
        player.development[:] = ["VICTORY_POINT"] * len(player.development)
        player.new_development[:] = ["VICTORY_POINT"] * len(player.new_development)
    after_view = changed.observe(me)["view"]
    after = st.encode_view(after_view, layout)
    assert np.array_equal(before.tokens, after.tokens)
    assert np.array_equal(before.flat, after.flat)
    # control: the same change to the observer's own hand is visible
    own = copy.deepcopy(env)
    own.game.players[me].resources[next(iter(own.game.players[me].resources))] += 1
    assert not np.array_equal(st.encode_view(own.observe(me)["view"], layout).flat, before.flat)


def test_opponent_victory_point_card_stays_hidden():
    env = _midgame("base", 3, False, seed=5, steps=300)
    view = env.observe(0)["view"]
    layout = st.Layout.from_view(view)
    before = st.encode_view(view, layout)
    other = copy.deepcopy(env)
    other.game.players[1].development.append("VICTORY_POINT")
    after = st.encode_view(other.observe(0)["view"], layout)
    # the public development count moves by one; nothing else may
    diff = np.flatnonzero(before.flat != after.flat)
    assert [layout.flat_names[i] for i in diff] == ["player.r1.development_count"]
    assert after.flat[layout.flat_names.index("player.r1.public_vp")] == \
        before.flat[layout.flat_names.index("player.r1.public_vp")]
    # the owner sees its own card in its hand token and true VP
    mine = st.encode_view(other.observe(1)["view"], layout)
    assert mine.flat[layout.flat_names.index("hand.hidden_vp_cards")] >= 1


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compression" / "extract_state_tokens.py"
    spec = importlib.util.spec_from_file_location("extract_state_tokens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_horizon_gain_and_censoring():
    module = _script()
    players = 2
    # 12 turn starts x 2 seats; seat 0 gains 1 VP per row, seat 1 nothing
    keys = np.array([(t, s, 0, 0, 0) for t in range(12) for s in range(players)], dtype=np.int32)
    vp = np.array([t if s == 0 else 2 for t in range(12) for s in range(players)], dtype=np.int16)
    gain, censor = module.horizon_gain(keys, vp, players, "completed")
    step = module.HORIZON_ROUNDS * players  # 10 turn starts later
    seat0 = np.flatnonzero(keys[:, 1] == 0)
    assert np.all(gain[seat0[:-step]] == step) and np.all(censor[seat0[:-step]] == 0)
    assert np.all(np.isnan(gain[seat0[-step:]])) and np.all(censor[seat0[-step:]] == 1)
    assert np.all(gain[keys[:, 1] == 1][:2] == 0)
    _, truncated = module.horizon_gain(keys, vp, players, "truncated")
    assert np.all(truncated[seat0[-step:]] == 2)


def test_walk_tokens_reproduces_a_recorded_game():
    from catan_engine.headless import play_game
    module = _script()
    row = play_game(11, ["weighted", "weighted", "random"], domestic_trade=False, target_score=10,
                    keep_replay=True, stats=False, board_seed=20261008)
    assert row["outcome"] == "completed"
    result = module.walk_tokens(row["replay"], 7)
    arrays = result["arrays"]
    assert result["winner"] == row["winner"] and result["final_vp"] == row["true_scores"]
    keys = arrays["keys"]
    assert np.all(keys[:, 4] == 7)
    assert all(list(keys[keys[:, 0] == t, 1]) == [0, 1, 2] for t in np.unique(keys[:, 0]))
    assert np.array_equal(arrays["won"], (keys[:, 1] == row["winner"]).astype(np.float32))
    broken = copy.deepcopy(row["replay"])
    broken["fingerprint"] = "0" * 64
    with pytest.raises(module.Mismatch):
        module.walk_tokens(broken, 7)
