"""Decision bank with counterfactual action values (state-compression milestone 2, base game).

The design (docs/superpowers/specs/2026-11-30-state-compression-design.md, revision item 6):
models pick an action from the mover's own view; every candidate is valued by PAIRED
Builder continuations over determinizations of the hidden state consistent with that
view; the primary metric is the paired win-value difference against Builder's own pick.
The value table is model-agnostic, so any model's pick is evaluated by lookup.

Rules: base CATAN, 3 players, 10 VP, no domestic trade, Builder in every seat.

Definitions as built
--------------------
- **Decision point**: a decision by the seat whose turn it is (``actor ==
  current_player``) in phase ``action`` (main phase, after the roll), with at least
  ``MIN_CANDIDATES`` (3) choice candidates. Every distinct candidate action has a
  distinct afterstate (different piece, place, or turn end), so this is "≥ 3
  distinct afterstates". At most ``POSITIONS_PER_GAME`` (2) are sampled per game,
  uniformly among the game's decision points with a seed fixed by the game index.
- **Candidates**: the legal single actions of type ``build_settlement``,
  ``build_city``, ``build_route`` with ``kind == "ROAD"``, ``buy_development`` and
  ``end_turn``. Roads are capped: all when ≤ ``ROAD_CAP`` (6), otherwise a
  deterministic sample of 6 seeded by the position (never by Builder's pick). These
  are the **choice set** offered to models (``choice`` mask).
- **Builder's pick** is Builder's own action at that point in the self-play game.
  When it is not in the choice set (a maritime trade, a development play, or an
  uncapped road), it is appended as an EXTRA candidate that is valued but is not
  offered to models (``choice`` False), so a model cannot learn "the odd one out".
- **Coverage**: of all own-turn main-phase decisions encountered in the self-play
  games, the fraction that qualify (``coverage`` in the bank manifest).

Determinization (``determinize_game``)
--------------------------------------
Everything hidden from the mover in the base game is resampled from pools computed
only from the mover's own view (public bank and supply, own hand and cards, public
plays), and then checked against the truth as a consistency assertion:

- opponents' resource hands: same counts, compositions dealt uniformly from the
  unseen resource pool (supply − bank − own hand);
- opponents' held development cards (old and new, same counts) and the deck order:
  dealt uniformly from the unseen pool (full deck − own cards − played knights −
  public non-knight plays);
- the game RNG (dice, steals) is reseeded from the continuation seed.

Development deals that would put an opponent's true VP at or above the target are
rejected (it would already have won on its own turn, contradicting the public fact
that the game is still running).

Pools are built in canonical order before shuffling, so the result depends only on
(view, seed), never on how the true hidden cards were allocated.

NOT determinized (approximations, stated): hands are resampled from the pool
UNIFORMLY, ignoring what the public event history would let a card-counter infer
(production and builds are public, so most opponent cards are in fact known); the
opponents' policies are fresh Builders (no carried-over bank-trade plan, their rng
seeded from the continuation), whose memory of public non-knight plays is restored
from the full public history.

Paired continuations
--------------------
For continuation ``j`` ONE determinization ``d_j`` is built; for EVERY candidate a copy
of ``d_j`` gets the candidate applied and all seats then play Builder to the end,
with the same game-RNG state and the same Builder seeds for every candidate (common
random numbers). Pairing is only as tight as the streams stay aligned: actions that
consume a different amount of randomness (a development draw, a 7, a steal, a
different number of Builder tie-breaks) desynchronise the dice from that point on.
Note buy_development's draw comes from d_j's reshuffled deck, never the true deck.

Model inputs
------------
Per candidate, the mover-view afterstate encoded by ``state_tokens.encode_view``
(tokens / types / mask / slots / flat) and Builder-56 (``sequence_rows.SNAPSHOT_FEATURES``).
Deterministic candidates have one afterstate (the mover's view does not depend on
hidden state; tested). ``buy_development`` reveals the drawn card, so it gets
``DRAWS`` (5) afterstates from determinized draws, each weighted 1/M. The
pre-decision state is stored too. These are afterstate rows: a value model trained
on turn-start rows is out of distribution on them (spec item 6).
"""
from __future__ import annotations

from collections import Counter
from copy import copy, deepcopy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import state_tokens as st
from .builder import builder_factory
from .builder_features import Position
from .headless import make_env
from .rl import SeafarersEnv
from .sequence_rows import SNAPSHOT_FEATURES

BANK_VERSION = 1
RULES = {"scenario": "base", "players": 3, "target_vp": 10, "domestic_trade": False,
         "turn_rule": "paired", "max_steps": 5000}
CANDIDATE_TYPES = ("build_settlement", "build_city", "build_route", "buy_development", "end_turn")
MIN_CANDIDATES = 3
ROAD_CAP = 6
POSITIONS_PER_GAME = 2
DRAWS = 5
# Disjoint from the seqval corpora, whose board seeds are 48-bit sha256 derivations
# of 20261008-20261011 (checked in tests/test_decision_bank.py).
BOARD_SEED_BASE = 900_000
GAME_SEED_BASE = 1_900_000
ARRAY_KEYS = ("pre_tokens", "pre_types", "pre_mask", "pre_slots", "pre_flat", "pre_b56",
              "after_tokens", "after_types", "after_mask", "after_slots", "after_flat", "after_b56",
              "after_candidate", "after_weight", "won", "margin", "final_vp", "cont_steps", "truncated")


def seed_of(*parts: Any) -> int:
    """A 48-bit seed from labelled parts; independent of process, order and hash seed."""
    text = "decision-bank|" + "|".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def board_seed(game_index: int, base: int = BOARD_SEED_BASE) -> int:
    return base + game_index


def game_seed(game_index: int, base: int = GAME_SEED_BASE) -> int:
    return base + game_index


def new_env(game_index: int, board_base: int = BOARD_SEED_BASE, game_base: int = GAME_SEED_BASE) -> SeafarersEnv:
    env = make_env(RULES["scenario"], RULES["players"], domestic_trade=RULES["domestic_trade"],
                   max_steps=RULES["max_steps"], fast=True, turn_rule=RULES["turn_rule"],
                   board_seed=board_seed(game_index, board_base))
    env.reset(seed=game_seed(game_index, game_base))
    return env


def fork_env(env: SeafarersEnv, game=None) -> SeafarersEnv:
    """An independent env on a deep copy of the game (or ``game``); events are shared read-only."""
    forked = copy(env)
    forked.game = deepcopy(env.game) if game is None else game
    forked.history = list(env.history)
    forked.trace = list(env.trace)
    return forked


def _key(action: dict) -> str:
    return json.dumps(action, sort_keys=True)


# ---------- decision points and candidates ----------

def own_main_decision(env: SeafarersEnv) -> bool:
    actor = env.actor
    return actor is not None and env.game.phase == "action" and actor == env.game.current_player


def legal_candidates(observation: dict) -> list[dict]:
    """Candidate-type legal actions in canonical order (roads only, no ships)."""
    found = [dict(a) for a in observation["action_templates"]
             if a["type"] in CANDIDATE_TYPES and (a["type"] != "build_route" or a.get("kind") == "ROAD")]
    return sorted(found, key=_key)


def choice_set(candidates: list[dict], position_seed: int) -> tuple[list[dict], dict]:
    """Apply the road cap. The sample depends on the position seed only, never on Builder's pick."""
    roads = [a for a in candidates if a["type"] == "build_route"]
    others = [a for a in candidates if a["type"] != "build_route"]
    kept = roads if len(roads) <= ROAD_CAP else sorted(
        random.Random(position_seed).sample(roads, ROAD_CAP), key=_key)
    return sorted(others + kept, key=_key), {"roads_legal": len(roads), "roads_kept": len(kept), "cap": ROAD_CAP}


def qualifies(observation: dict) -> bool:
    candidates = legal_candidates(observation)
    roads = sum(a["type"] == "build_route" for a in candidates)
    return len(candidates) - roads + min(roads, ROAD_CAP) >= MIN_CANDIDATES


# ---------- self-play games (phase 1) ----------

def play_game(game_index: int, board_base: int = BOARD_SEED_BASE, game_base: int = GAME_SEED_BASE) -> dict:
    """Builder self-play on a fresh random board; logs own-turn main-phase decisions and samples ≤ 2.

    Non-default seed bases (a separate training bank) prefix the position ids with
    ``b<board_base>-`` so their pick/road-cap/continuation seeds differ from the default bank's.
    """
    env = new_env(game_index, board_base, game_base)
    observation = env.observe()
    seed = game_seed(game_index, game_base)
    agents = [builder_factory(seed * 1009 + seat) for seat in range(RULES["players"])]
    encountered, points = 0, []
    while env.actor is not None:
        actor = env.actor
        own = own_main_decision(env)
        action = agents[actor].choose_action(observation)
        if own:
            encountered += 1
            if qualifies(observation):
                points.append({"step": env.steps, "mover": actor, "turn": env.game.turn, "builder_action": action})
        observation = env.step(actor, action)["observation"]
    default = (board_base, game_base) == (BOARD_SEED_BASE, GAME_SEED_BASE)
    prefix = "" if default else f"b{board_base}-"
    pick_seed = seed_of("pick", game_index) if default else seed_of("pick", board_base, game_base, game_index)
    chosen = sorted(random.Random(pick_seed).sample(
        range(len(points)), min(POSITIONS_PER_GAME, len(points))))
    return {"game_index": game_index, "board_seed": board_seed(game_index, board_base), "seed": seed,
            "outcome": "completed" if env.terminated else "truncated", "winner": env.game.winner,
            "steps": env.steps, "turns": env.game.turn, "own_main_decisions": encountered,
            "qualifying": len(points),
            "positions": [{**points[i], "position_id": f"{prefix}g{game_index:05d}-s{points[i]['step']:04d}",
                           "game_index": game_index} for i in chosen],
            "replay": env.replay_record(), "qualifying_builder_types": dict(Counter(
                p["builder_action"]["type"] for p in points))}


def env_at(replay: dict, step: int) -> SeafarersEnv:
    return SeafarersEnv.replay({**replay, "decisions": replay["decisions"][:step]}, fast=True, verify=False)


# ---------- determinization ----------

def public_nonknight_plays(history: list[dict]) -> Counter:
    """Non-knight development plays are public actions; every seat can count them."""
    return Counter(event["action"]["card"] for event in history
                   if event["action"]["type"] == "play_development" and event["action"]["card"] != "KNIGHT")


def unseen_pools(game, mover: int, history: list[dict]) -> tuple[Counter, Counter]:
    """(resources, development cards) the mover cannot locate, computed from its view only.

    Resources: supply − public bank − own hand = the opponents' hands combined.
    Development: full deck − own held cards − all played knights − public non-knight
    plays = the deck plus the opponents' held cards. Both are checked against the truth.
    """
    view = game.view(mover)
    supply = view["supply"]["resources"]
    resources = Counter({r: supply - view["bank"][r] - view["you"]["resources"][r] for r in view["bank"]})
    development = Counter(game.development_supply)
    development.subtract(view["you"]["development_cards"] + view["you"]["new_development_cards"])
    development.subtract({"KNIGHT": sum(p["played_knights"] for p in view["players"])})
    development.subtract(public_nonknight_plays(history))
    true_resources = Counter()
    true_development = Counter(game.development_deck)
    for p in game.players:
        if p.id != mover:
            true_resources.update({r.name: n for r, n in p.resources.items()})
            true_development.update(p.development + p.new_development)
    if +resources != +true_resources or +development != +true_development or min(
            [0, *resources.values(), *development.values()]) < 0:
        raise AssertionError("view-derived unseen pools disagree with the game (history incomplete?)")
    return +resources, +development


def determinize_game(game, mover: int, seed: int, history: list[dict]):
    """A copy of ``game`` with every fact hidden from ``mover`` resampled consistently with its view."""
    pool_resources, pool_development = unseen_pools(game, mover, history)
    result = deepcopy(game)
    rng = random.Random(seed_of("determinize", seed))
    opponents = [p for p in result.players if p.id != mover]
    cards = [name for name in sorted(pool_resources) for _ in range(pool_resources[name])]
    rng.shuffle(cards)
    for p in opponents:
        count = sum(p.resources.values())
        dealt, cards = Counter(cards[:count]), cards[count:]
        p.resources = {r: dealt.get(r.name, 0) for r in p.resources}
    # An opponent holding enough hidden VP cards to have reached the target would already
    # have won on its own turn, so such deals contradict the public fact that the game goes
    # on: rejection-sample them away (only when the truth itself satisfies the constraint).
    target = result.target_score
    constrained = all(game._score(p.id, reveal_vp=True) < target for p in game.players if p.id != mover)
    pool = [name for name in sorted(pool_development) for _ in range(pool_development[name])]
    for _ in range(10_000):
        developments = list(pool)
        rng.shuffle(developments)
        for p in opponents:
            old, new = len(p.development), len(p.new_development)
            p.development, p.new_development = developments[:old], developments[old:old + new]
            developments = developments[old + new:]
        if not constrained or all(result._score(p.id, reveal_vp=True) < target for p in opponents):
            break
    else:
        raise RuntimeError("no development deal keeps every opponent below the target")
    result.development_deck = developments
    result.rng = random.Random(seed_of("dice", seed))
    if "dice_rng" in vars(result):  # isolated dice stream: never let a determinization see the real future rolls
        result.dice_rng = random.Random(seed_of("isolated-dice", seed))
    return result


def determinize(env: SeafarersEnv, mover: int, seed: int) -> SeafarersEnv:
    """``determinize_game`` wrapped in a forked env (history kept for observations)."""
    return fork_env(env, determinize_game(env.game, mover, seed, env.history))


# ---------- continuations ----------

def continuation_agents(env: SeafarersEnv, seed: int) -> list:
    """Fresh Builders seeded by the continuation; their public-play memory restored from the history."""
    plays = public_nonknight_plays(env.history)
    agents = []
    for seat in range(env.players):
        agent = builder_factory(seed_of("agent", seed, seat))
        agent.used_nonknights = Counter(plays)
        agent.last_event = env.history[-1]["step"] if env.history else -1
        agents.append(agent)
    return agents


def play_out(env: SeafarersEnv, agents: list) -> None:
    observation = env.observe() if env.actor is not None else None
    while env.actor is not None:
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]


def continuation(determinized: SeafarersEnv, mover: int, action: dict, seed: int) -> dict:
    """Apply ``action`` to a copy of the determinized env, then Builder in every seat to the end."""
    env = fork_env(determinized)
    start = env.steps
    env.step(mover, dict(action))
    play_out(env, continuation_agents(env, seed))
    game = env.game
    final = [game._score(i, reveal_vp=True) for i in range(env.players)]
    return {"won": int(game.winner == mover), "margin": final[mover] - max(v for i, v in enumerate(final) if i != mover),
            "final_vp": final[mover], "steps": env.steps - start, "truncated": bool(env.truncated)}


# ---------- model inputs ----------

def encode_mover(env: SeafarersEnv, mover: int, layout: st.Layout | None = None) -> dict:
    """The mover-view state tokens and Builder-56, from the mover's observation only."""
    observation = env.observe(mover)
    encoded = st.encode_view(observation["view"], layout)
    values = Position.from_observation(
        {**observation, "known_development_plays": dict(public_nonknight_plays(env.history))}).feature_values()
    return {"tokens": encoded.tokens, "types": encoded.types, "mask": encoded.mask, "slots": encoded.slots,
            "flat": encoded.flat, "b56": np.asarray([values[name] for name in SNAPSHOT_FEATURES], dtype=np.float32)}


def afterstates(env: SeafarersEnv, mover: int, action: dict, position_seed: int, draws: int,
                layout: st.Layout) -> list[dict]:
    """Encoded mover-view afterstates; a development purchase draws from ``draws`` determinizations."""
    if action["type"] == "buy_development":
        rows = []
        for m in range(draws):
            after = determinize(env, mover, seed_of("draw", position_seed, m))
            after.step(mover, dict(action))
            rows.append(encode_mover(after, mover, layout))
        return rows
    after = fork_env(env)
    after.step(mover, dict(action))
    return [encode_mover(after, mover, layout)]


# ---------- one position (phase 2) ----------

def build_position(entry: dict, replay: dict, continuations: int, draws: int = DRAWS) -> dict:
    """All candidates of one decision point, their afterstates and the paired value table."""
    started = time.perf_counter()
    env = env_at(replay, entry["step"])
    mover = entry["mover"]
    if env.actor != mover or not own_main_decision(env):
        raise ValueError(f"{entry['position_id']}: replay is not at the mover's main-phase decision")
    observation = env.observe(mover)
    position_seed = seed_of("position", entry["position_id"])
    choices, roads = choice_set(legal_candidates(observation), position_seed)
    builder_action = entry["builder_action"]
    candidates, choice = list(choices), [True] * len(choices)
    if _key(builder_action) not in {_key(a) for a in choices}:
        candidates.append(builder_action)
        choice.append(False)
    builder_index = [_key(a) for a in candidates].index(_key(builder_action))
    layout = st.Layout.from_view(observation["view"])
    pre = encode_mover(env, mover, layout)
    rows, owner, weight = [], [], []
    for c, action in enumerate(candidates):
        found = afterstates(env, mover, action, position_seed, draws, layout)
        rows.extend(found)
        owner.extend([c] * len(found))
        weight.extend([1.0 / len(found)] * len(found))
    encoded = time.perf_counter()
    shape = (len(candidates), continuations)
    won, margin, final_vp = np.zeros(shape, np.int8), np.zeros(shape, np.int16), np.zeros(shape, np.int16)
    steps, truncated = np.zeros(shape, np.int32), np.zeros(shape, bool)
    for j in range(continuations):
        cont_seed = seed_of("continuation", entry["position_id"], j)
        world = determinize(env, mover, cont_seed)
        for c, action in enumerate(candidates):
            result = continuation(world, mover, action, cont_seed)
            won[c, j], margin[c, j], final_vp[c, j] = result["won"], result["margin"], result["final_vp"]
            steps[c, j], truncated[c, j] = result["steps"], result["truncated"]
    finished = time.perf_counter()
    stack = lambda key: np.stack([row[key] for row in rows])
    arrays = {f"pre_{k}": v for k, v in pre.items()}
    arrays.update({f"after_{k}": stack(k) for k in ("tokens", "types", "mask", "slots", "flat", "b56")})
    arrays.update(after_candidate=np.asarray(owner, np.int16), after_weight=np.asarray(weight, np.float32),
                  won=won, margin=margin, final_vp=final_vp, cont_steps=steps, truncated=truncated)
    meta = {"bank_version": BANK_VERSION, "encoder_version": st.ENCODER_VERSION,
            "position_id": entry["position_id"], "game_index": entry["game_index"],
            "board_seed": replay["board_seed"], "seed": replay["seed"], "step": entry["step"],
            "turn": entry["turn"], "mover": mover, "candidates": candidates, "choice": choice,
            "builder_index": builder_index, "builder_extra": not choice[builder_index], "roads": roads,
            "continuations": continuations, "draws": draws, "true_vp": env.game._score(mover, reveal_vp=True),
            "seconds": {"encode": round(encoded - started, 3), "continuations": round(finished - encoded, 3),
                        "per_continuation": round((finished - encoded) / max(1, won.size), 4)},
            "flat_names_signature": hashlib.sha256("|".join(layout.flat_names).encode()).hexdigest()[:16]}
    return {"meta": meta, "arrays": arrays}


def position_task(item: tuple) -> dict:
    """Process-pool worker: build one position and save it; returns its meta."""
    entry, replay, continuations, draws, path = item
    position = build_position(entry, replay, continuations, draws)
    save_position(position, Path(path))
    return position["meta"]


def save_position(position: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, meta=np.asarray(json.dumps(position["meta"])), **position["arrays"])
    temporary.replace(path)


def load_position(path: Path) -> dict:
    with np.load(path) as data:
        return {"meta": json.loads(str(data["meta"])), "arrays": {k: data[k] for k in ARRAY_KEYS}}


def load_bank(directory: str | Path) -> list[dict]:
    """The positions listed in ``bank.json`` (in its order); without a manifest, every stored file by id."""
    directory = Path(directory)
    manifest = directory / "bank.json"
    if manifest.exists():
        ids = json.loads(manifest.read_text())["positions"]
        return [load_position(directory / "positions" / f"{position_id}.npz") for position_id in ids]
    return [load_position(path) for path in sorted(Path(directory, "positions").glob("*.npz"))
            if not path.name.endswith(".tmp.npz")]


# ---------- evaluation ----------

def candidate_values(position: dict) -> np.ndarray:
    """Mean mover win over the paired continuations, per candidate."""
    return position["arrays"]["won"].astype(np.float64).mean(axis=1)


def candidate_rows(position: dict, candidate: int) -> dict[str, np.ndarray]:
    """One candidate's afterstate rows (leading axis = its draws; 1 unless buy_development)."""
    arrays = position["arrays"]
    select = arrays["after_candidate"] == candidate
    return {key: arrays[f"after_{key}"][select] for key in ("tokens", "types", "mask", "slots", "flat", "b56", "weight")}


def score_candidates(position: dict, value: Callable[[dict], float]) -> np.ndarray:
    """``value(afterstate_rows) -> float`` for every CHOICE candidate; extras get -inf.

    ``afterstate_rows`` is ``candidate_rows`` (keys tokens/types/mask/slots/flat/b56/weight),
    so a model averages over a purchase's draws itself (see ``mean_over_rows``).
    """
    choice = position["meta"]["choice"]
    return np.asarray([float(value(candidate_rows(position, c))) if choice[c] else -np.inf
                       for c in range(len(choice))])


def mean_over_rows(row_value: Callable[[dict], np.ndarray]) -> Callable[[dict], float]:
    """Lift a per-row value (arrays -> [rows]) to a weighted mean over a candidate's afterstates."""
    def value(rows: dict) -> float:
        return float(np.dot(np.asarray(row_value(rows), dtype=np.float64), rows["weight"]))
    return value


def picks_from_value(bank: list[dict], value: Callable[[dict], float]) -> list[int]:
    """Argmax of ``score_candidates`` per position (first index on ties)."""
    return [int(np.argmax(score_candidates(position, value))) for position in bank]


def _bootstrap_ci(values: np.ndarray, rounds: int, seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(rounds, len(values)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def evaluate_picks(bank: list[dict], picks: dict[str, list[int] | dict[str, int]], *,
                   rounds: int = 2000, seed: int = 0) -> dict[str, dict]:
    """Per model: mean paired win difference vs Builder's pick with a 95% bootstrap CI over positions.

    ``picks[model]`` is a candidate index per position, as a list in bank order or a dict by
    position id. Picks must be in the choice set; only the model named ``builder`` may pick
    its own extra candidate. Oracle regret (best candidate's mean minus the pick's) and top-1 agreement
    with the oracle and with Builder are DESCRIPTIVE only: the oracle is the max over noisy
    means, biased upward.
    """
    values = [candidate_values(p) for p in bank]
    margins = [p["arrays"]["margin"].astype(np.float64).mean(axis=1) for p in bank]
    builder = [p["meta"]["builder_index"] for p in bank]
    oracle = [int(np.argmax(np.where(p["meta"]["choice"], v, -np.inf))) for p, v in zip(bank, values)]
    report = {}
    for model, chosen in picks.items():
        if isinstance(chosen, dict):
            chosen = [chosen[p["meta"]["position_id"]] for p in bank]
        if len(chosen) != len(bank):
            raise ValueError(f"{model}: {len(chosen)} picks for {len(bank)} positions")
        for p, c in zip(bank, chosen):
            if not 0 <= c < len(p["meta"]["candidates"]):
                raise ValueError(f"{model}: pick {c} out of range at {p['meta']['position_id']}")
            if not p["meta"]["choice"][c] and not (model == "builder" and c == p["meta"]["builder_index"]):
                raise ValueError(f"{model}: pick {c} is a Builder-only extra at {p['meta']['position_id']}")
        diff = np.asarray([v[c] - v[b] for v, c, b in zip(values, chosen, builder)])
        report[model] = {
            "positions": len(bank), "win_diff_vs_builder": float(diff.mean()) if len(diff) else None,
            "ci95": _bootstrap_ci(diff, rounds, seed),
            "margin_diff_vs_builder": float(np.mean([m[c] - m[b] for m, c, b in zip(margins, chosen, builder)])),
            "oracle_regret": float(np.mean([v[o] - v[c] for v, o, c in zip(values, oracle, chosen)])),
            "agree_oracle": float(np.mean([c == o for c, o in zip(chosen, oracle)])),
            "agree_builder": float(np.mean([c == b for c, b in zip(chosen, builder)]))}
    return report
