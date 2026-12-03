"""Trade-decision bank: mine trade decision points from saved games and label every alternative with paired
counterfactual play-outs. See docs/benchmarks/trade-bank-2026-12-02.md.

**State rebuild.** A stored game is re-played live (same seeds, same policies, ``counterfactual._setup``
from luck-eval), checking every chosen action against the replay's decision list and the final state
fingerprint against the stored one. At each candidate decision point the whole state, policies included,
is pickled *before* the decision (``(env, agents, observation)``, as ``counterfactual`` snapshots).

**Points.** (a) *propose*: a trader's first offer slot in its post-roll window; (b) *respond*: a trader
answering a pending offer it can pay. Per game a stratified sample (phase early/mid/late by the top VP;
responses split by the action actually taken), each with a sampling weight.

**Alternatives.** Respond: accept / reject (baseline). Propose: no offer (baseline) and the distinct
*trades* the offers can produce. The offers are TTB's offer, every implemented proposer rule's choice
over the full swap pool, and up to 4 other legal 1:1 / 2:1 / 2:2 swaps with the highest own ETB gain
that some opponent would accept. Each offer goes to "all" (the engine asks ascending seats, first accept
wins) or to one seat; who accepts is TTB's decision on the responder's real hand. An offer nobody
accepts is the baseline (the window is one offer, then closed, in every proposal branch), so only
distinct (offer, partner) trades are played out.

**Paired play-outs.** Each branch restores the snapshot, turns every TheoryNegotiator into plain TTB,
reseeds with ``counterfactual.reseed`` (development deck and fog bag re-dealt, the same for every branch
of a seed) and installs ``CRNRandom``: dice come from their own stream indexed by die number, so every
branch sees the same dice sequence; other chance (steals, random discards) uses a second stream. K seeds
per point, the same K for every branch (common random numbers).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .counterfactual import Diverged, _setup, reseed
from .trader import TradeWrapper, TurnsToBuildNegotiator, _view, offer_key
from .trade_theories import HandTracker, TheoryNegotiator, scalar
from .trade_rules import (PointView, RaceValuer, RuleContext, enumerate_swaps, generous_candidates, norm,
                          phase_of, proposer_rules, ttb_candidates)

RUNS_ROOT = Path("/home/meta_arcuz/code/catan/work/trade-theories-20261202/runs")
MAP_RUNS = {
    "base": ["ctl-base", "r1-base-t1l05", "r1-base-t1l10", "r1-base-t2"],
    "ns": ["ctl-ns", "r1-ns-t1l05", "r1-ns-t1l10"],
    "fi": ["ctl-fi", "r1-fi-t1l05", "r1-fi-t1l10"],
}
HOLDOUT_FROM_BOARD = 200          # boards 200..249 of every map are the holdout split
GOLD_BOARDS = range(150, 200)     # reserved for high-precision gold labels
TOP_OTHER_OFFERS = 4
MAX_TRADE_BRANCHES = 8
HORIZONS = (5, 10, 15)
PER_GAME = {"propose": 2, "respond_accepted": 1, "respond_rejected": 1}   # per phase


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


# --------------------------------------------------------------------------- common random numbers

class CRNRandom(random.Random):
    """Engine RNG for paired branches. ``randint(1, 6)`` (the dice; the engine calls it exactly twice per
    roll and nowhere else) returns die number i of a stream fixed by (seed, i), so every branch of a seed
    sees the same dice sequence however its other random draws differ. Everything else uses the normal
    Mersenne stream seeded by ``seed``."""

    def __init__(self, seed: int = 0, die_index: int = 0):
        super().__init__(seed)
        self.crn_seed, self.die_index = seed, die_index

    def randint(self, a, b):
        if (a, b) == (1, 6):
            i, self.die_index = self.die_index, self.die_index + 1
            return 1 + _h(f"die|{self.crn_seed}|{i}") % 6
        return super().randint(a, b)

    def __reduce__(self):   # random.Random's own reduce would drop the extra attributes
        return (_crn_restore, (self.crn_seed, self.die_index, self.getstate()))


def _crn_restore(seed, die_index, state):
    rng = CRNRandom(seed, die_index)
    rng.setstate(state)
    return rng


class SemanticRandom(random.Random):
    """Random draws keyed by semantic game context rather than global consumption order."""

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.crn_seed, self.turn, self.actor = seed, 0, -1
        self.counters: dict[tuple, int] = {}

    def at(self, turn: int, actor: int | None):
        if turn != self.turn:
            self.counters = {}
        self.turn, self.actor = turn, -1 if actor is None else actor
        return self

    def _sub(self, method: str) -> random.Random:
        key = (method, self.turn, self.actor)
        n = self.counters.get(key, 0)
        self.counters[key] = n + 1
        return random.Random(_h(f"sem|{self.crn_seed}|{self.turn}|{self.actor}|{method}|{n}"))

    def random(self): return self._sub("random").random()
    def randint(self, a, b): return self._sub("randint").randint(a, b)
    def randrange(self, *args): return self._sub("randrange").randrange(*args)
    def choice(self, seq): return self._sub("choice").choice(seq)
    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        return self._sub("choices").choices(population, weights, cum_weights=cum_weights, k=k)
    def sample(self, population, k, *, counts=None):
        return self._sub("sample").sample(population, k, counts=counts)
    def shuffle(self, x): return self._sub("shuffle").shuffle(x)
    def uniform(self, a, b): return self._sub("uniform").uniform(a, b)
    def getrandbits(self, k): return self._sub("getrandbits").getrandbits(k)

    def __reduce__(self):
        return (_semantic_restore, (self.crn_seed, self.turn, self.actor, self.counters, self.getstate()))


def _semantic_restore(seed, turn, actor, counters, state):
    rng = SemanticRandom(seed)
    rng.turn, rng.actor, rng.counters = turn, actor, dict(counters)
    rng.setstate(state)
    return rng


class KeyedDeck(list):
    """Development deck whose no-argument pop is keyed to the semantic RNG context."""

    def __init__(self, cards=(), rng: SemanticRandom | None = None, counters=None):
        super().__init__(cards)
        self.rng = rng if rng is not None else SemanticRandom()
        self.counters = dict(counters or {})

    def pop(self, index=None):
        if index is not None:
            return super().pop(index)
        key = (self.rng.turn, self.rng.actor)
        n = self.counters.get(key, 0)
        self.counters[key] = n + 1
        sub = random.Random(_h(f"dev|{self.rng.crn_seed}|{key[0]}|{key[1]}|{n}"))
        return super().pop(sub.randrange(len(self)))

    def __reduce__(self):
        return (_keyed_deck_restore, (list(self), self.rng, self.counters))


def _keyed_deck_restore(cards, rng, counters):
    return KeyedDeck(cards, rng, counters)


# --------------------------------------------------------------------------- helpers

def neutralize(agents) -> None:
    """Every TheoryNegotiator becomes TTB exactly (all flags off; trade_theories guarantees identity)."""
    for agent in agents:
        neg = getattr(agent, "negotiator", None)
        if isinstance(neg, TheoryNegotiator):
            neg.relative, neg.acceptance, neg.embargo, neg.generous = None, False, False, False


def rolls(game) -> int:
    return sum(game.roll_counts.values())


def true_scores(game) -> list[int]:
    return [game._score(i, reveal_vp=True) for i in range(len(game.players))]


def compact_obs(observation: dict) -> dict:
    """The observation without the static layout, the log and the event window (layout kept per game)."""
    view = {k: v for k, v in observation["view"].items() if k not in ("layout", "log", "visible_events")}
    return {**{k: v for k, v in observation.items() if k != "view"}, "view": view}


def full_obs(compact: dict, layout: dict) -> dict:
    return {**compact, "view": {**compact["view"], "layout": layout, "visible_events": []}}


class _MemoContext:
    """A TTB context with memoised scores (hands as tuples)."""

    def __init__(self, ctx):
        self.ctx, self.memo = ctx, {}
        self.targets, self.cap = ctx.targets, ctx.cap

    def score(self, hand):
        key = tuple(round(hand[r], 6) for r in sorted(hand))
        if key not in self.memo:
            self.memo[key] = self.ctx.score(hand)
        return self.memo[key]

    def target(self, hand):
        return self.ctx.target(hand)

    def ranked(self, hand):
        return self.ctx.ranked(hand)


class Responder:
    """Seat ``o``'s exact TTB answer to an offer, on its real observation (what the play-out will do)."""

    def __init__(self, env, agents, seat: int, seafarers: bool):
        self.seat = seat
        self.obs = env.observe(seat)
        self.ttb = TurnsToBuildNegotiator(seafarers=seafarers)
        self.ttb.nonknight_plays = getattr(agents[seat].negotiator, "nonknight_plays", 0)
        self.context = _MemoContext(self.ttb.context(self.obs))
        self.ttb.context = lambda observation, c=self.context: c
        self.hand = dict(self.obs["view"]["you"]["resources"])

    def accepts(self, proposer: int, give: dict, receive: dict) -> bool:
        view = dict(self.obs["view"])
        view["pending_trade"] = {"from": proposer, "to": "all", "give": norm(give), "receive": norm(receive)}
        return self.ttb.respond({**self.obs, "view": view}).accept

    def gain(self, give: dict, get: dict) -> float:
        """Exact scalar ETB gain of this seat giving ``give`` and getting ``get``."""
        from .trader import _apply
        if any(self.hand[r] < k for r, k in give.items()):
            return 0.0
        return scalar(self.context.score(self.hand)) - scalar(self.context.score(_apply(self.hand, norm(give), norm(get))))


# --------------------------------------------------------------------------- game selection

def read_rows(run_dir: Path) -> list[dict]:
    path = run_dir / "games.jsonl.gz"
    rows = []
    if path.exists():
        with gzip.open(path, "rt") as handle:
            rows = [json.loads(line) for line in handle]
    elif (run_dir / "games.partial.jsonl").exists():
        rows = [json.loads(line) for line in (run_dir / "games.partial.jsonl").read_text().splitlines() if line]
    return [r for r in rows if r.get("outcome") == "completed"]


def select_games(runs_root: Path, map_name: str, boards: int) -> list[dict]:
    """One game per board: a run of the map and a rotation chosen by hash (diversifies seat/candidate)."""
    runs = [(name, read_rows(runs_root / f"trade-theories-{name}")) for name in MAP_RUNS[map_name]]
    runs = [(n, rows) for n, rows in runs if rows]
    out = []
    for b in range(boards):
        h = _h(f"{map_name}|board|{b}")
        for attempt in range(len(runs)):
            name, rows = runs[(h + attempt) % len(runs)]
            candidates = sorted((r for r in rows if r["board_index"] == b), key=lambda r: r["task_id"])
            if candidates:
                row = candidates[(h // 7) % len(candidates)]
                out.append({"map": map_name, "run": name, "run_dir": str(runs_root / f"trade-theories-{name}"),
                            "row": row})
                break
    return out


# --------------------------------------------------------------------------- extraction

def _proposal_outcomes(decisions: list[dict], step: int) -> dict:
    """What actually happened at a proposal point: the action and, for an offer, who accepted."""
    action = decisions[step]["action"]
    out = {"action": action, "partner": None}
    if action["type"] == "propose_trade":
        for d in decisions[step + 1:]:
            t = d["action"]["type"]
            if t == "accept_trade":
                out["partner"] = d["player"]
                break
            if t != "reject_trade":
                break
    return out


def extract_game(task: dict, snapshot_dir: Path) -> dict:
    spec = json.loads((Path(task["run_dir"]) / "spec.json").read_text())
    row = task["row"]
    with gzip.open(Path(task["run_dir"]) / row["replay_file"], "rt") as handle:
        record = json.load(handle)
    decisions = record["decisions"]
    env, agents, obs = _setup(spec, row)
    n = len(agents)
    seafarers = spec["rules"]["scenario"] != "base"
    target = env.game.target_score
    trackers = [HandTracker() for _ in range(n)]
    layout = obs["view"]["layout"]
    candidates = []   # (kind, step, seat, phase, blob, tracker hands, scores)
    i = 0
    while env.actor is not None:
        actor = env.actor
        agent = agents[actor]
        view = _view(obs)
        trackers[actor].update(view)
        if i % 16 == 0:
            for s in range(n):
                if s != actor:
                    trackers[s].update(_view(env.observe(s)))
        kind = None
        if isinstance(agent, TradeWrapper) and agent.negotiator.supports(view):
            templates = obs["action_templates"]
            if (view["phase"] == "trade_response" and any(t["type"] == "accept_trade" for t in templates)
                    and view["pending_trade"] and view["pending_trade"]["from"] != actor):
                kind = "respond"
            else:
                agent._sync(obs)
                if agent._offers == 0 and agent.window_open(obs):
                    kind = "propose"
        blob = None
        if kind:
            scores = true_scores(env.game)
            phase = "early" if max(scores) / target < 0.4 else "mid" if max(scores) / target < 0.7 else "late"
            blob = pickle.dumps((env, agents, obs))
            candidates.append({"kind": kind, "step": i, "seat": actor, "phase": phase, "blob": blob,
                               "tracker": [dict(h) for h in trackers[actor].hands], "gaps": trackers[actor].gaps,
                               "true_scores": scores, "rolls": rolls(env.game)})
        action = agent.choose_action(obs)
        if kind:
            candidates[-1]["nonknight_plays"] = agent.negotiator.nonknight_plays
        if i >= len(decisions) or action != decisions[i]["action"] or actor != decisions[i]["player"]:
            raise Diverged(f"{task['run']}/{row['task_id']}: live action differs from the replay at step {i}")
        obs = env.step(actor, action)["observation"]
        i += 1
    if i != len(decisions) or env.fingerprint() != record["fingerprint"]:
        raise Diverged(f"{task['run']}/{row['task_id']}: re-play did not reproduce the stored fingerprint")

    # stratified sample per game
    rng = random.Random(_h(f"select|{task['map']}|{task['run']}|{row['task_id']}"))
    strata = defaultdict(list)
    for c in candidates:
        if c["kind"] == "respond":
            taken = decisions[c["step"]]["action"]["type"] == "accept_trade"
            c["stratum"] = ("respond_accepted" if taken else "respond_rejected", c["phase"])
        else:
            c["stratum"] = ("propose", c["phase"])
        strata[c["stratum"]].append(c)
    frequency = Counter(f"{c['kind']}|{c['seat']}" for c in candidates)
    points = []
    for stratum in sorted(strata):
        pool = strata[stratum][:]
        rng.shuffle(pool)
        want = PER_GAME[stratum[0]]
        attempts = 0
        chosen = []
        for c in pool:
            if len(chosen) >= want or attempts >= 4 * want:
                break
            attempts += 1
            point = build_point(task, c, decisions, layout, seafarers)
            if point is None:
                continue
            chosen.append((c, point))
        for c, point in chosen:
            # weight: eligible candidates of this stratum per selected point (stratified estimator weight).
            # Proposal windows where no alternative trades are not choices; the eligible share is estimated
            # from the candidates tried (chosen / attempts).
            eligible = len(strata[stratum]) * len(chosen) / attempts
            point["weight"] = eligible / len(chosen)
            point["stratum_size"] = len(strata[stratum])
            snap = snapshot_dir / f"{point['id']}.pkl.z"
            snap.write_bytes(zlib.compress(c["blob"], 6))
            point["snapshot"] = snap.name
            points.append(point)
    return {"game": {"map": task["map"], "run": task["run"], "task_id": row["task_id"],
                     "board_index": row["board_index"], "seats": row["seats"], "layout": layout,
                     "candidates": dict(frequency), "steps": i, "winner": row["winner"]},
            "points": points}


def build_point(task: dict, c: dict, decisions: list[dict], layout: dict, seafarers: bool) -> dict | None:
    """Alternatives, proxies and the actual action of one candidate (None if not a real choice)."""
    env, agents, obs = pickle.loads(c["blob"])
    seat, step = c["seat"], c["step"]
    row = task["row"]
    pv = PointView(obs, c["tracker"], c["nonknight_plays"], seafarers)
    rctx = RuleContext(pv)
    view = pv.view
    n = pv.n
    pid = f"{task['map']}-{task['run']}-{row['task_id']}-s{step}"
    race = RaceValuer()
    base = {"id": pid, "map": task["map"], "run": task["run"], "task_id": row["task_id"],
            "board_index": row["board_index"], "split": "holdout" if row["board_index"] >= HOLDOUT_FROM_BOARD else "dev",
            "replay_file": row["replay_file"], "step": step, "seat": seat, "kind": c["kind"],
            "phase": c["phase"], "public_phase": phase_of(pv), "rolls": c["rolls"],
            "seat_policy": row["seats"][seat], "target": pv.target,
            "public_vp": [pv.vp(s) for s in range(n)], "own_vp": pv.own_vp(),
            "oracle_true_vp": c["true_scores"], "tracker": c["tracker"], "tracker_gaps": c["gaps"],
            "nonknight_plays": c["nonknight_plays"], "obs": compact_obs(obs),
            "race_w_public": race.win(pv)}
    responders = {o: Responder(env, agents, o, seafarers) for o in range(n)}
    base["oracle_hands"] = [responders[o].hand for o in range(n)]
    if c["kind"] == "respond":
        trade = view["pending_trade"]
        proposer = trade["from"]
        my_give, my_get = norm(trade["receive"]), norm(trade["give"])
        etb_exact = [0.0] * n
        etb_exact[seat] = responders[seat].gain(my_give, my_get)
        etb_exact[proposer] = responders[proposer].gain(my_get, my_give)
        pub = rctx.etb.value(pv, seat, my_give, my_get, proposer)
        rw = race.value(pv, seat, my_give, my_get, proposer)
        actual = decisions[step]["action"]["type"]
        base.update({
            "pending": {"from": proposer, "to": trade["to"], "give": my_get, "receive": my_give},
            "branches": [{"id": "reject"},
                         {"id": "accept", "give": my_give, "get": my_get, "partner": proposer,
                          "etb_exact": etb_exact, "etb_public": [pub[s] for s in range(n)],
                          "race_public": [rw[s] for s in range(n)]}],
            "baseline": "reject",
            "actual": {"action": actual, "branch": "accept" if actual == "accept_trade" else "reject"},
            "features": {"g_self": pub[seat], "g_partner": pub[proposer],
                         "gap": pv.vp(proposer) - pv.own_vp(),
                         "partner_is_leader": proposer == pv.leader() and pv.vp(proposer) >= pv.own_vp()},
        })
        return base

    # proposal point
    hand = pv.hand(seat)
    cands, target_obj, distance = ttb_candidates(pv)
    pool = enumerate_swaps(hand)
    if target_obj is not None and distance >= 3:
        pool += [o for o in generous_candidates(pv, target_obj) if offer_key(*o) not in {offer_key(*p) for p in pool}]
    acceptors: dict[tuple, list[int]] = {}

    def acc(give, receive):
        key = offer_key(give, receive)
        if key not in acceptors:
            acceptors[key] = [o for o in range(n) if o != seat and responders[o].accepts(seat, give, receive)]
        return acceptors[key]

    def outcome(give, receive, to):
        a = acc(give, receive)
        if to == "all":
            return a[0] if a else None
        return to if to in a else None

    rules = proposer_rules()
    choices = {name: rule.choose(rctx, pool) for name, rule in rules.items()}
    offers: list[tuple[dict, dict]] = []
    priority: list[tuple] = []   # (offer, to) whose outcomes must be labelled first

    def add_offer(o):
        if offer_key(*o) not in {offer_key(*x) for x in offers}:
            offers.append(({r: k for r, k in o[0].items() if k}, {r: k for r, k in o[1].items() if k}))

    for name, choice in choices.items():
        if choice is not None:
            add_offer(choice[:2])
            priority.append((offer_key(*choice[:2]), choice[2]))
    acceptable = [o for o in pool if acc(*o)]
    acceptable.sort(key=lambda o: (-rctx.mine(*o), sum(o[0].values()), offer_key(*o)))
    extra = 0
    for o in acceptable:
        if extra >= TOP_OTHER_OFFERS:
            break
        if offer_key(*o) not in {offer_key(*x) for x in offers}:
            add_offer(o)
            extra += 1
    if not any(acc(*o) for o in offers):
        return None   # every alternative is "no trade": not a choice
    branches = [{"id": "none"}]
    ids: dict[tuple, str] = {}

    def branch_for(give, receive, partner) -> str:
        key = (offer_key(give, receive), partner)
        if key in ids:
            return ids[key]
        if len(branches) - 1 >= MAX_TRADE_BRANCHES:
            return "unlabelled"
        bid = f"t{len(branches)}"
        ids[key] = bid
        etb_exact = [0.0] * n
        etb_exact[seat] = responders[seat].gain(give, receive)
        etb_exact[partner] = responders[partner].gain(receive, give)
        pub = rctx.etb.value(pv, seat, give, receive, partner)
        rw = race.value(pv, seat, give, receive, partner)
        branches.append({"id": bid, "give": give, "get": receive, "partner": partner,
                         "etb_exact": etb_exact, "etb_public": [pub[s] for s in range(n)],
                         "race_public": [rw[s] for s in range(n)],
                         "features": {"g_self": pub[seat], "g_partner": pub[partner],
                                      "gap": pv.vp(partner) - pv.own_vp(),
                                      "partner_is_leader": partner == pv.leader() and pv.vp(partner) >= pv.own_vp()}})
        return bid

    by_key = {offer_key(*o): o for o in offers}
    for key, to in priority:
        o = by_key[key]
        p = outcome(*o, to)
        if p is not None:
            branch_for(*o, p)
    offer_rows = []
    for give, receive in offers:
        route = {}
        for to in ["all"] + [o for o in range(n) if o != seat]:
            p = outcome(give, receive, to)
            route[str(to)] = "none" if p is None else branch_for(give, receive, p)
        offer_rows.append({"give": give, "receive": receive, "acceptors": acc(give, receive),
                           "own_gain_public": rctx.mine(give, receive), "routes": route,
                           "in_ttb_candidates": any(offer_key(*x) == offer_key(give, receive) for x in cands)})
    actual = _proposal_outcomes(decisions, step)
    act = actual["action"]
    if act["type"] == "propose_trade":
        p = actual["partner"]
        bid = "none" if p is None else ids.get((offer_key(act["give"], act["receive"]), p), "unlabelled")
    else:
        bid = "none"
    base.update({"offers": offer_rows, "branches": branches, "baseline": "none",
                 "rule_choices_at_extraction": {k: (None if v is None else [v[0], v[1], v[2]]) for k, v in choices.items()},
                 "actual": {"action": act, "partner": actual["partner"], "branch": bid}})
    return base


def _extract_worker(args):
    task, snapshot_dir = args
    try:
        return extract_game(task, Path(snapshot_dir))
    except Diverged as error:
        return {"error": str(error), "diverged": True, "task": task["row"]["task_id"], "run": task["run"]}
    except Exception as error:   # pragma: no cover - reported, never silently dropped
        import traceback
        return {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-1500:],
                "task": task["row"]["task_id"], "run": task["run"]}


def _pool(workers: int):
    import multiprocessing
    os.environ["PYTHONHASHSEED"] = "0"   # spawned workers replay the Builder exactly
    return multiprocessing.get_context("spawn").Pool(workers)


def check_load(limit: float = 6.0, force: bool = False) -> None:
    load = os.getloadavg()[0]
    if load >= limit and not force:
        raise SystemExit(f"1-minute load {load:.2f} >= {limit}; not starting (use --force)")


def cmd_extract(args) -> None:
    check_load(force=args.force)
    bank = Path(args.bank)
    for map_name in args.maps.split(","):
        out = bank / f"points-{map_name}.jsonl.gz"
        if out.exists():
            print(f"{out} exists; skipping {map_name}")
            continue
        snapshot_dir = bank / "snapshots" / map_name
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        (bank / "meta.json").write_text(json.dumps({"runs_root": str(Path(args.runs).resolve()),
                                                     "holdout_from_board": HOLDOUT_FROM_BOARD}))
        tasks = select_games(Path(args.runs), map_name, args.boards)
        t0 = time.time()
        points, games, errors = [], [], []
        with _pool(args.workers) as pool:
            for result in pool.imap_unordered(_extract_worker, [(t, str(snapshot_dir)) for t in tasks]):
                if "error" in result:
                    errors.append(result)
                    print("ERROR", result.get("run"), result.get("task"), result["error"], file=sys.stderr)
                    continue
                games.append(result["game"])
                points.extend(result["points"])
        points.sort(key=lambda p: p["id"])
        games.sort(key=lambda g: (g["board_index"], g["run"]))
        tmp = out.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as handle:
            for p in points:
                handle.write(json.dumps(p) + "\n")
        tmp.rename(out)
        with gzip.open(bank / f"games-{map_name}.jsonl.gz", "wt") as handle:
            for g in games:
                handle.write(json.dumps(g) + "\n")
        kinds = Counter((p["kind"], p["split"]) for p in points)
        print(f"{map_name}: {len(games)} games, {len(points)} points {dict(kinds)}, "
              f"{len(errors)} errors, {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- loading

def load_points(bank: Path, maps: list[str] | None = None) -> list[dict]:
    points = []
    for path in sorted(bank.glob("points-*.jsonl.gz")):
        if maps and path.name[len("points-"):-len(".jsonl.gz")] not in maps:
            continue
        with gzip.open(path, "rt") as handle:
            points.extend(json.loads(line) for line in handle)
    return points


def load_layouts(bank: Path) -> dict[tuple, dict]:
    layouts = {}
    for path in sorted(bank.glob("games-*.jsonl.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                g = json.loads(line)
                layouts[(g["map"], g["run"], g["task_id"])] = g["layout"]
    return layouts


def point_view(point: dict, layouts: dict) -> PointView:
    layout = layouts[(point["map"], point["run"], point["task_id"])]
    return PointView(full_obs(point["obs"], layout), point["tracker"], point["nonknight_plays"],
                     point["map"] != "base")


def load_snapshot(bank: Path, point: dict) -> bytes:
    return zlib.decompress((bank / "snapshots" / point["map"] / point["snapshot"]).read_bytes())


# --------------------------------------------------------------------------- play-outs

def seed_for(point_id: str, k: int) -> int:
    return _h(f"crn|{point_id}|{k}")


def _force(env, agents, obs, point: dict, branch: dict):
    """Apply the branch's decision at the point; returns the next observation."""
    seat = point["seat"]
    agent = agents[seat]
    if point["kind"] == "respond":
        agent.choose_action(obs)   # keeps the wrapper's and base policy's memory as in the real decision
        want = "accept_trade" if branch["id"] == "accept" else "reject_trade"
        templates = [t for t in obs["action_templates"] if t["type"] == want]
        if not templates:
            raise RuntimeError(f"{want} not legal at {point['id']}")
        return env.step(seat, dict(templates[0]))["observation"]
    agent._sync(obs)
    agent.negotiator.observe(obs)
    if branch["id"] == "none":
        agent._closed = True
        return env.step(seat, agent.choose_action(obs))["observation"]
    give, receive, partner = branch["give"], branch["get"], branch["partner"]
    agent._offered.add(offer_key(give, receive) + (partner,))
    agent._offers += 1
    agent._closed = True   # one offer per window in every branch
    agent.stats["offers"] += 1
    return env.step(seat, {"type": "propose_trade", "to": partner, "give": dict(give),
                           "receive": dict(receive)})["observation"]


def _force_branch(env, agents, obs, point: dict, branch: dict | None):
    """Apply a branch, retaining the pre-decision pending trade for play-out accounting."""
    before = env.game.pending_trade
    if branch is not None:
        obs = _force(env, agents, obs, point, branch)
    return obs, before


def restore_branch_state(blob: bytes, point: dict, branch: dict):
    """Restore a bank snapshot and apply only ``branch``'s forced decision actions."""
    env, agents, obs = pickle.loads(blob)
    obs, _ = _force_branch(env, agents, obs, point, branch)
    return env, agents, obs


def run_branch(blob: bytes, point: dict, branch: dict, seed: int | None, *, fingerprint: bool = False,
               crn: str = "dice", capture_rounds: tuple[int, ...] = (),
               stop_after_rounds: int | None = None) -> dict:
    """Play one branch to the end. ``seed=None`` keeps the original chance (exact-replay check)."""
    entered = time.perf_counter() if capture_rounds else None
    if any(type(h) is not int or h < 0 for h in capture_rounds):
        raise ValueError("capture rounds must be non-negative integers")
    if stop_after_rounds is not None and (type(stop_after_rounds) is not int or stop_after_rounds < 0):
        raise ValueError("stop_after_rounds must be a non-negative integer or None")
    env, agents, obs = pickle.loads(blob)
    game = env.game
    if seed is not None:
        neutralize(agents)
        reseed(game, seed, {}, {t: len(d) for t, d in game.progress_decks.items()})
        if crn == "dice":
            game.rng = CRNRandom(seed)
        elif crn == "semantic":
            game.rng = SemanticRandom(seed)
            game.development_deck = KeyedDeck(game.development_deck, game.rng)
        else:
            raise ValueError(f"unknown CRN mode: {crn}")
    n = len(agents)
    r0 = rolls(game)
    vp = {h: None for h in HORIZONS}
    dice_seen = []
    turn = None
    cap = {}
    cap_started = time.perf_counter() if capture_rounds else None
    setup_time = cap_started - entered if capture_rounds else None
    stopped = False

    def capture(h: int) -> None:
        # Import only on the opt-in path: ordinary labels retain their old import and execution path.
        from .trade_bank_value import features
        cap[h] = {"x": [features(game, s).tolist() for s in range(n)],
                  "t": time.perf_counter() - cap_started, "steps": env.steps}

    def policy_crn():
        # Policy tie-break RNGs restart at every game turn from (seed, turn, seat): branches whose states
        # agree use the same tie-breaks again, whatever draws an earlier divergence consumed.
        nonlocal turn
        if seed is not None and game.turn != turn:
            turn = game.turn
            for s, agent in enumerate(agents):
                base = getattr(agent, "base", agent)
                if isinstance(getattr(base, "rng", None), random.Random):
                    base.rng = random.Random(_h(f"policy|{seed}|{turn}|{s}"))
    trade_partner = None
    pending_id = None
    if branch is not None:
        policy_crn()
        if seed is not None and crn == "semantic":
            game.rng.at(game.turn, point["seat"])
        obs, before = _force_branch(env, agents, obs, point, branch)
        if point["kind"] == "respond" and branch["id"] == "accept" and game.pending_trade is None:
            trade_partner = (before["from"], point["seat"])
        elif game.pending_trade is not None:
            pending_id = game.pending_trade["id"]
    for h in capture_rounds:
        if h == 0 and h not in cap:
            capture(h)
    last = rolls(game)
    while env.actor is not None:
        policy_crn()
        actor = env.actor
        if seed is not None and crn == "semantic":
            game.rng.at(game.turn, actor)
        action = agents[actor].choose_action(obs)
        if pending_id is not None and action["type"] == "accept_trade" and game.pending_trade \
                and game.pending_trade["id"] == pending_id:
            trade_partner = (game.pending_trade["from"], actor)
        obs = env.step(actor, action)["observation"]
        if pending_id is not None and (game.pending_trade is None or game.pending_trade["id"] != pending_id):
            pending_id = None
        r = rolls(game)
        if r != last:
            last = r
            if fingerprint and len(dice_seen) < 40:
                dice_seen.append(game.last_roll and list(game.last_roll))
            for h in HORIZONS:
                if vp[h] is None and r - r0 >= h * n:
                    vp[h] = true_scores(game)
            for h in capture_rounds:
                if h not in cap and r - r0 >= h * n:
                    capture(h)
            # A natural game ending at this boundary remains an exact outcome.  Otherwise stop only after
            # recording every capture due at the boundary.
            if stop_after_rounds is not None and r - r0 >= stop_after_rounds * n and env.actor is not None:
                stopped = True
                break
    final = true_scores(game)
    for h in HORIZONS:
        if vp[h] is None:
            vp[h] = final
    out = {"w": game.winner if game.winner is not None else -1, "tr": bool(env.truncated),
           "vp5": vp[5], "vp10": vp[10], "vp15": vp[15], "vpf": final,
           "rounds": round((rolls(game) - r0) / n, 2), "steps": env.steps, "trade": trade_partner}
    if stop_after_rounds is not None:
        out.update({"w": -1 if stopped else out["w"], "tr": False if stopped else out["tr"],
                    "stopped": stopped})
    if fingerprint:
        out["fp"] = env.fingerprint()
        out["dice"] = dice_seen
    if capture_rounds:
        for h in capture_rounds:
            if h not in cap:
                capture(h)
        out["cap"] = {h: cap[h] for h in capture_rounds}
        out["t_setup"] = setup_time
    return out


def label_point(bank: Path, point: dict, k: int, check: bool = False, crn: str = "dice") -> dict:
    blob = load_snapshot(bank, point)
    t0 = time.time()
    result = {"id": point["id"], "map": point["map"], "k": k, "crn": crn, "branches": {}}
    for branch in point["branches"]:
        result["branches"][branch["id"]] = [run_branch(blob, point, branch, seed_for(point["id"], j), crn=crn)
                                            for j in range(k)]
    if check:   # determinism: re-run the first trade branch's first seed and compare with fingerprints
        branch = point["branches"][1]
        a = run_branch(blob, point, branch, seed_for(point["id"], 0), fingerprint=True, crn=crn)
        b = run_branch(blob, point, branch, seed_for(point["id"], 0), fingerprint=True, crn=crn)
        first = result["branches"][branch["id"]][0]
        result["determinism"] = {"same_fingerprint": a["fp"] == b["fp"],
                                 "same_as_label": all(a[x] == first[x] for x in first)}
    result["seconds"] = round(time.time() - t0, 2)
    return result


def _label_worker(args):
    bank, point, k, check, crn = args
    try:
        return label_point(Path(bank), point, k, check, crn)
    except Exception as error:   # reported per point; retried on resume
        import traceback
        return {"id": point["id"], "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-1500:]}


def label_order(points: list[dict]) -> list[dict]:
    """Prefix-balanced order: within each map points by hash; maps interleaved round-robin, so any
    prefix of the run is a stratified random subsample of the bank."""
    by_map = defaultdict(list)
    for p in points:
        by_map[p["map"]].append(p)
    for m in by_map:
        by_map[m].sort(key=lambda p: _h(f"order|{p['id']}"))
    out, i = [], 0
    maps = sorted(by_map)
    while any(i < len(by_map[m]) for m in maps):
        for m in maps:
            if i < len(by_map[m]):
                out.append(by_map[m][i])
        i += 1
    return out


def label_selected(bank: Path, out: Path, points: list[dict], *, k: int, workers: int, crn: str,
                   check: int = 0, worker=None, task_factory=None,
                   resume_fields: dict | None = None) -> None:
    """Label selected points with append-safe resume semantics (shared by bank and gold CLIs)."""
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in item:
                expected = {"crn": crn, "k": k, **(resume_fields or {})}
                actual = {"crn": item.get("crn", "dice"), "k": item.get("k"),
                          **{name: item.get(name) for name in (resume_fields or {})}}
                if actual != expected:
                    raise SystemExit(f"refusing to append: existing labels use {actual}; requested {expected}")
                done.add(item["id"])
    todo = [p for p in points if p["id"] not in done]
    print(f"{len(points)} points, {len(done)} done, {len(todo)} to label, K={k}, CRN={crn}", flush=True)
    t0 = time.time()
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as handle, _pool(workers) as pool:
        make_task = task_factory or (lambda p, index: (str(bank), p, k, index < check, crn))
        tasks = [make_task(p, index) for index, p in enumerate(todo)]
        for result in pool.imap(worker or _label_worker, tasks):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            count += 1
            if count % 10 == 0 or count == len(todo):
                rate = (time.time() - t0) / count
                print(f"{count}/{len(todo)} labelled, {rate:.1f}s/point wall, ETA {rate * (len(todo) - count) / 3600:.1f}h",
                      flush=True)


def cmd_label(args) -> None:
    check_load(force=args.force)
    bank = Path(args.bank)
    points = label_order(load_points(bank, args.maps.split(",") if args.maps else None))
    if args.per_map:
        seen = Counter()
        chosen = []
        for p in points:
            if seen[p["map"]] < args.per_map:
                seen[p["map"]] += 1
                chosen.append(p)
        points = chosen
    label_selected(bank, Path(args.out), points, k=args.k, workers=args.workers, crn=args.crn, check=args.check)


# --------------------------------------------------------------------------- validation

def cmd_validate(args) -> None:
    """Bank state = replay state at the step; snapshot with the original chance reproduces the stored game;
    labels are deterministic given a seed; a refused offer is the baseline."""
    from .rl import SeafarersEnv
    bank = Path(args.bank)
    points = label_order(load_points(bank))[: args.n]
    report = Counter()
    for p in points:
        blob = load_snapshot(bank, p)
        env, agents, obs = pickle.loads(blob)
        meta = bank / "meta.json"
        root = Path(json.loads(meta.read_text())["runs_root"]) if meta.exists() else RUNS_ROOT
        with gzip.open(root / f"trade-theories-{p['run']}" / p["replay_file"], "rt") as handle:
            record = json.load(handle)
        prefix = {**record, "decisions": record["decisions"][: p["step"]], "fingerprint": None}
        replayed = SeafarersEnv.replay(prefix, fast=True, verify=False)
        report["state_equals_replay_prefix"] += replayed.fingerprint() == env.fingerprint()
        full = run_branch(blob, p, None, None, fingerprint=True)
        report["original_chance_reproduces_game"] += full["fp"] == record["fingerprint"]
        branch = p["branches"][-1]
        a = run_branch(blob, p, branch, seed_for(p["id"], 0), fingerprint=True, crn=args.crn)
        b = run_branch(blob, p, branch, seed_for(p["id"], 0), fingerprint=True, crn=args.crn)
        report["branch_deterministic"] += a == b
        base = p["branches"][0]
        c = run_branch(blob, p, base, seed_for(p["id"], 0), crn=args.crn)
        report["checked"] += 1
        if p["kind"] == "propose":
            # an offer nobody accepts is identical to "none" (one offer per window)
            refused = next((o for o in p["offers"] if not o["acceptors"]), None)
            if refused is not None:
                fake = {"id": "probe", "give": refused["give"], "get": refused["receive"],
                        "partner": next(s for s in range(len(p["public_vp"])) if s != p["seat"])}
                d = run_branch(blob, p, fake, seed_for(p["id"], 0), crn=args.crn)
                keys = ("w", "vp5", "vp10", "vp15", "vpf", "rounds")
                report["refused_offer_equals_none"] += all(c[x] == d[x] for x in keys)
                report["refused_offer_checked"] += 1
        # same dice across branches: the roll sequences of two different branches agree
        e = run_branch(blob, p, base, seed_for(p["id"], 0), fingerprint=True, crn=args.crn)
        m = min(len(a["dice"]), len(e["dice"]))
        report["dice_shared"] += a["dice"][:m] == e["dice"][:m]
        report["dice_rolls_compared"] += m
    print(json.dumps(dict(report), indent=1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runs", default=str(RUNS_ROOT))
    e.add_argument("--bank", required=True)
    e.add_argument("--maps", default="base,ns,fi")
    e.add_argument("--boards", type=int, default=250)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--force", action="store_true")
    e.set_defaults(func=cmd_extract)
    lab = sub.add_parser("label")
    lab.add_argument("--bank", required=True)
    lab.add_argument("--out", required=True)
    lab.add_argument("--k", type=int, default=8)
    lab.add_argument("--workers", type=int, default=2)
    lab.add_argument("--maps", default="")
    lab.add_argument("--per-map", type=int, default=0, help="label only the first N points of each map (pilot)")
    lab.add_argument("--check", type=int, default=0, help="determinism re-run on the first N points")
    lab.add_argument("--force", action="store_true")
    lab.add_argument("--crn", choices=("dice", "semantic"), default="dice")
    lab.set_defaults(func=cmd_label)
    v = sub.add_parser("validate")
    v.add_argument("--bank", required=True)
    v.add_argument("--n", type=int, default=6)
    v.add_argument("--crn", choices=("dice", "semantic"), default="dice")
    v.set_defaults(func=cmd_validate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
