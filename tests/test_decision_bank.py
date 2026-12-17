"""decision_bank: determinization keeps the mover's view, pairing is reproducible, afterstates are exact."""
from collections import Counter
import json

import numpy as np
import pytest

from catan_engine import decision_bank as db
from catan_engine import experiments as ex


@pytest.fixture(scope="module")
def game():
    return db.play_game(0)


@pytest.fixture(scope="module")
def point(game):
    entry = game["positions"][0]
    return entry, db.env_at(game["replay"], entry["step"])


def _hidden(game_state, mover):
    return [(dict(p.resources), list(p.development), list(p.new_development))
            for p in game_state.players if p.id != mover] + [list(game_state.development_deck)]


def test_board_seeds_disjoint_from_seqval():
    seqval = set()
    for base, count in ((20261008, 1200), (20261009, 1200), (20261010, 1200), (20261011, 300)):
        for board in range(count):
            seqval.add(ex._derive(base, f"board|{board}", set()))
    assert not seqval & {db.board_seed(i) for i in range(100_000)}


def test_sampled_points_qualify(game, point):
    entry, env = point
    assert game["qualifying"] >= len(game["positions"]) > 0
    assert 0 < game["qualifying"] <= game["own_main_decisions"]
    assert db.own_main_decision(env) and env.actor == entry["mover"]
    assert db.qualifies(env.observe(entry["mover"]))
    db.fork_env(env).step(entry["mover"], dict(entry["builder_action"]))  # Builder's pick is legal here


def test_determinization_keeps_mover_view_and_resamples_hidden(point):
    entry, env = point
    mover = entry["mover"]
    before = json.dumps(env.observe(mover), sort_keys=True)
    changed = 0
    for seed in range(8):
        world = db.determinize(env, mover, seed)
        assert json.dumps(world.observe(mover), sort_keys=True) == before
        assert env.game.rng.getstate() != world.game.rng.getstate()
        for true_p, new_p in zip(env.game.players, world.game.players):
            assert sum(new_p.resources.values()) == sum(true_p.resources.values())
            assert len(new_p.development) == len(true_p.development)
            assert len(new_p.new_development) == len(true_p.new_development)
        assert len(world.game.development_deck) == len(env.game.development_deck)
        assert all(world.game._score(p.id, reveal_vp=True) < world.game.target_score
                   for p in world.game.players if p.id != mover)
        for r in env.game.bank:  # conservation
            assert world.game.bank[r] + sum(p.resources[r] for p in world.game.players) == \
                env.game.bank[r] + sum(p.resources[r] for p in env.game.players)
        changed += _hidden(world.game, mover) != _hidden(env.game, mover)
    assert changed >= 6
    assert json.dumps(env.observe(mover), sort_keys=True) == before  # the truth is untouched


def test_determinization_depends_only_on_the_view(point):
    """Moving hidden cards between opponents (same counts) cannot change any determinization."""
    entry, env = point
    mover = entry["mover"]
    a, b = [p for p in env.game.players if p.id != mover]
    give_a = next((r for r, n in a.resources.items() if n), None)
    give_b = next((r for r, n in b.resources.items() if n and r != give_a), None)
    if give_a is None or give_b is None:
        pytest.skip("opponents' hands too small to swap")
    other = db.fork_env(env)
    oa, ob = [p for p in other.game.players if p.id != mover]
    oa.resources[give_a] -= 1; ob.resources[give_a] += 1
    ob.resources[give_b] -= 1; oa.resources[give_b] += 1
    other.game.development_deck.reverse()
    assert _hidden(other.game, mover) != _hidden(env.game, mover)
    for seed in range(3):
        assert (_hidden(db.determinize(env, mover, seed).game, mover)
                == _hidden(db.determinize(other, mover, seed).game, mover))


def test_paired_continuations_reproducible(point):
    entry, env = point
    mover = entry["mover"]
    action = entry["builder_action"]
    world = db.determinize(env, mover, 11)
    first = db.continuation(world, mover, action, 11)
    assert db.continuation(world, mover, action, 11) == first
    assert db.continuation(db.determinize(env, mover, 11), mover, action, 11) == first
    assert json.dumps(world.observe(mover), sort_keys=True) == json.dumps(env.observe(mover), sort_keys=True)


def test_afterstates_match_applying_the_action(point):
    entry, env = point
    mover = entry["mover"]
    observation = env.observe(mover)
    layout = db.st.Layout.from_view(observation["view"])
    candidates, _ = db.choice_set(db.legal_candidates(observation), 5)
    assert len(candidates) >= db.MIN_CANDIDATES
    assert all(a["type"] in db.CANDIDATE_TYPES for a in candidates)
    for action in candidates:
        rows = db.afterstates(env, mover, action, 5, 3, layout)
        if action["type"] == "buy_development":
            assert len(rows) == 3
            continue
        assert len(rows) == 1
        manual = db.fork_env(env)
        manual.step(mover, dict(action))
        expected = db.encode_mover(manual, mover, layout)
        # The mover's afterstate view is the same in any determinization.
        world = db.determinize(env, mover, 2)
        world.step(mover, dict(action))
        alternative = db.encode_mover(world, mover, layout)
        for key in ("tokens", "flat", "b56", "mask"):
            assert np.array_equal(rows[0][key], expected[key])
            assert np.array_equal(rows[0][key], alternative[key])


def _purchase_point(replay):
    """The first own-turn main-phase decision of the game where buying a development card is legal."""
    for step in range(len(replay["decisions"])):
        env = db.env_at(replay, step)
        if db.own_main_decision(env) and any(
                a["type"] == "buy_development" for a in env.observe(env.actor)["action_templates"]):
            return env, env.actor
    pytest.skip("no purchase point in this game")


def test_purchase_afterstates_draw_from_the_unseen_pool(game):
    env, mover = _purchase_point(game["replay"])
    layout = db.st.Layout.from_view(env.observe(mover)["view"])
    rows = db.afterstates(env, mover, {"type": "buy_development"}, 9, 4, layout)
    assert len(rows) == 4
    pool = db.unseen_pools(env.game, mover, env.history)[1]
    own = Counter(env.game.players[mover].new_development)
    for m in range(4):
        world = db.determinize(env, mover, db.seed_of("draw", 1, m))
        world.step(mover, {"type": "buy_development"})
        drawn = Counter(world.game.players[mover].new_development) - own
        assert sum(drawn.values()) == 1 and next(iter(drawn)) in pool


def test_tiny_bank_end_to_end(game, tmp_path):
    bank = []
    for entry in game["positions"][:2]:
        position = db.build_position(entry, game["replay"], continuations=2, draws=2)
        path = tmp_path / "positions" / f"{entry['position_id']}.npz"
        db.save_position(position, path)
        loaded = db.load_position(path)
        assert loaded["meta"] == json.loads(json.dumps(position["meta"]))
        for key in db.ARRAY_KEYS:
            assert np.array_equal(loaded["arrays"][key], position["arrays"][key])
        meta, arrays = loaded["meta"], loaded["arrays"]
        C = len(meta["candidates"])
        assert arrays["won"].shape == (C, 2) and set(np.unique(arrays["after_candidate"])) == set(range(C))
        assert meta["candidates"][meta["builder_index"]] == entry["builder_action"]
        assert sum(meta["choice"]) >= db.MIN_CANDIDATES
        for c in range(C):
            assert np.isclose(arrays["after_weight"][arrays["after_candidate"] == c].sum(), 1.0)
        bank.append(loaded)
    assert len(db.load_bank(tmp_path)) == len(bank) == 2
    builder = [p["meta"]["builder_index"] for p in bank]
    oracle = [int(np.argmax(np.where(p["meta"]["choice"], db.candidate_values(p), -np.inf))) for p in bank]
    vp_model = db.mean_over_rows(lambda rows: rows["b56"][:, db.SNAPSHOT_FEATURES.index("vp")])
    report = db.evaluate_picks(bank, {"builder": builder, "oracle": oracle,
                                      "vp": db.picks_from_value(bank, vp_model)}, rounds=200)
    assert report["builder"]["win_diff_vs_builder"] == 0 and report["builder"]["agree_builder"] == 1
    assert report["oracle"]["oracle_regret"] == 0 and report["oracle"]["win_diff_vs_builder"] >= 0
    assert report["vp"]["positions"] == 2 and report["vp"]["ci95"] is not None
    scores = db.score_candidates(bank[0], vp_model)
    assert all(np.isinf(s) == (not c) for s, c in zip(scores, bank[0]["meta"]["choice"]))
    # Same position, same seeds: the value table reproduces.
    again = db.build_position(game["positions"][0], game["replay"], continuations=2, draws=2)
    assert np.array_equal(again["arrays"]["won"], bank[0]["arrays"]["won"])
    assert np.array_equal(again["arrays"]["margin"], bank[0]["arrays"]["margin"])


def test_seed_bases_default_unchanged_and_recorded(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "decision_bank_script", Path(__file__).resolve().parents[1] / "scripts" / "compression" / "decision_bank.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert (db.BOARD_SEED_BASE, db.GAME_SEED_BASE) == (900_000, 1_900_000)
    assert db.board_seed(7) == 900_007 and db.game_seed(7) == 1_900_007
    default = db.play_game(0)  # the module fixture's game, through the explicit defaults
    assert default["board_seed"] == 900_000 and default["seed"] == 1_900_000
    assert all(p["position_id"].startswith("g00000-") for p in default["positions"])
    out = tmp_path / "bank"
    assert script.main(["build", "--out", str(out), "--positions", "1", "--continuations", "1", "--draws", "1",
                        "--workers", "1", "--board-seed-base", "920000", "--game-seed-base", "1920000"]) == 0
    manifest = json.loads((out / "bank.json").read_text())
    assert manifest["definitions"]["board_seed_base"] == 920_000
    assert manifest["definitions"]["game_seed_base"] == 1_920_000
    meta = db.load_bank(out)[0]["meta"]
    assert meta["board_seed"] == 920_000 + meta["game_index"] and meta["seed"] == 1_920_000 + meta["game_index"]
    assert meta["position_id"].startswith("b920000-g")
    with pytest.raises(SystemExit):  # resuming with other bases refuses
        script.main(["build", "--out", str(out), "--positions", "1", "--continuations", "1", "--draws", "1",
                     "--workers", "1"])
    (out / "bank.json").unlink()  # an interrupted build (no manifest yet) checks the games themselves
    with pytest.raises(SystemExit, match="board/game seeds"):
        script.main(["build", "--out", str(out), "--positions", "1", "--continuations", "1", "--draws", "1",
                     "--workers", "1", "--board-seed-base", "920000", "--game-seed-base", "1900000"])
