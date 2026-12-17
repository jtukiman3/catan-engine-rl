"""Row-extractor contracts for scripts/training/fit_brief_importance.py: no hidden inputs, aligned labels."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "training"))
import fit_brief_importance as fbi  # noqa: E402
from catan_engine.builder import builder_factory  # noqa: E402
from catan_engine.model import Resource  # noqa: E402

SEED = 798_000_001


def advance(seed, turn):
    env, _, observation = fbi.new_game(seed)
    agents = [builder_factory(seed * 1009 + s) for s in range(fbi.PLAYERS)]
    while env.actor is not None and not (env.game.phase == "roll" and env.game.turn >= turn):
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    return env


def test_layouts_vary_by_seed_and_reach_the_observation():
    from catan_engine.headless import make_env
    tiles = lambda obs: {k: (h["terrain"], h["number"]) for k, h in obs["view"]["layout"]["hexes"].items()}
    fixed = tiles(make_env("base", fbi.PLAYERS, domestic_trade=False).reset(seed=SEED))
    env, fingerprint, observation = fbi.new_game(SEED)
    _, other_fingerprint, other = fbi.new_game(SEED + 1)
    assert fingerprint != other_fingerprint and tiles(observation) != tiles(other)
    assert tiles(observation) != fixed  # not the shipped fixed base map
    # The seat sees exactly the board the engine produces from.
    assert tiles(observation) == {h.id: (h.terrain.name.lower(), h.number) for h in env.game.board.hexes.values()}
    assert env.game.board.hexes[env.game.board.robber_hex].number is None


@pytest.mark.parametrize("seat", range(fbi.PLAYERS))
def test_row_features_ignore_opponent_cards_deck_and_rng(seat):
    env = advance(SEED, 24)
    for player in env.game.players:
        if player.id != seat and not player.development:
            player.development.append(env.game.development_deck.pop())  # a hidden card to relabel
    before = fbi.seat_features(env, seat, fbi.PublicPlays())
    hidden = deepcopy(env)
    game = hidden.game
    others = [p for p in game.players if p.id != seat]
    assert sum(sum(p.resources.values()) for p in others) > 0, "test needs opponent cards to bite"
    flip = lambda cards: ["KNIGHT" if c == "VICTORY_POINT" else "VICTORY_POINT" for c in cards]
    for player in others:
        # Same public counts, different identities (including hidden VP cards).
        total = sum(player.resources.values())
        player.resources = {r: 0 for r in player.resources} | {Resource.ORE: total}
        player.development, player.new_development = flip(player.development), flip(player.new_development)
    game.development_deck.reverse()
    game.rng.seed(12345)
    assert fbi.seat_features(hidden, seat, fbi.PublicPlays()) == before
    # Positive control: the seat's own hand is an input.
    own = deepcopy(env)
    own.game.players[seat].resources[Resource.BRICK] += 3
    assert fbi.seat_features(own, seat, fbi.PublicPlays()) != before


def test_rows_are_per_seat_turn_starts_with_winner_labels(tmp_path):
    import numpy as np
    fbi.collect_chunk((str(tmp_path), SEED, 1))
    data = np.load(tmp_path / f"rows/chunk-{SEED}.npz")
    names = [str(n) for n in data["names"]]
    (game,) = fbi.json.loads((tmp_path / f"rows/chunk-{SEED}.json").read_text())
    assert game["outcome"] == "completed" and game["rows"] == len(data["seed"])
    turns = data["turn"].reshape(-1, fbi.PLAYERS)
    assert (turns == turns[:, :1]).all() and (np.diff(turns[:, 0]) > 0).all()
    assert (data["seat"].reshape(-1, fbi.PLAYERS) == np.arange(fbi.PLAYERS)).all()
    assert (data["won"] == (data["seat"] == game["winner"])).all()
    x = data["x"]
    # own_turn is 1 exactly for the seat about to roll; nobody has already won.
    assert (x[:, names.index("own_turn")] == (data["seat"] == data["current"])).all()
    assert (x[:, names.index("vp")] < fbi.TARGET).all()
