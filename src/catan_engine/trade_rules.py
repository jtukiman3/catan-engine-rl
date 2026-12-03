"""Protocol-agnostic trade valuation and proposer/acceptor rules for the offline trade bank.

A rule never sees the engine's trade protocol. It sees a ``PointView`` (the deciding seat's observation,
its public hand-tracker estimates of every seat and its public development-play memory) and candidate
*swaps*. Two pieces, kept apart so an "open offer" protocol (I offer X, the responder names what it
wants) can reuse them later:

* a **swap valuer**: ``value(pv, seat, give, get, partner) -> {seat: delta}`` for every seat, where
  ``seat`` gives ``give`` to ``partner`` and gets ``get``. Two are provided: ``EtbValuer`` (scalar ETB
  gain, ``min + 0.5 * second``, "turns saved"; the trade_theories machinery) and ``RaceValuer`` (change in
  the race win estimate ``W_j = P(T_j < min_k T_k)`` from ETB pace).
* **role functions**: ``ProposerRule.choose(ctx, offers) -> (give, receive, to) | None`` over candidate
  (give, receive) swaps and recipients ``"all"`` / one opponent seat, and ``AcceptorRule.accept(ctx, give,
  get, partner) -> bool`` from the acceptor's side.

Everything reads only the deciding seat's information (own exact hand; others from the public tracker).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
import json
import math
from typing import Any, Iterable

from .seafarers import RESOURCE_NAMES
from .trader import (COSTS, TurnsToBuildNegotiator, _apply, _view, etb, offer_key)
from .trade_theories import TheoryNegotiator, scalar

R = RESOURCE_NAMES
VP_TARGETS = ("city", "settlement", "road+settlement", "ship+settlement")


def norm(side: dict) -> dict[str, int]:
    return {r: int(side.get(r, 0)) for r in R}


def n_cards(side: dict) -> int:
    return sum(side.values())


# --------------------------------------------------------------------------- point view

class PointView:
    """What the deciding seat knows at a bank point (no hidden information)."""

    def __init__(self, observation: dict[str, Any], tracker_hands: list[dict[str, float]], nonknight_plays: int,
                 seafarers: bool):
        self.obs = observation
        self.view = _view(observation)
        self.me = self.view["you"]["id"]
        self.n = len(self.view["players"])
        self.target = self.view["scenario"]["target_score"]
        self.seafarers = seafarers
        self.neg = TheoryNegotiator(seafarers=seafarers, relative=0.0)   # relative only enables helpers
        self.neg.nonknight_plays = nonknight_plays
        self.neg.tracker.hands = [dict(h) for h in tracker_hands]
        self._contexts: dict[int, Any] = {}
        self._scores: dict[tuple, tuple[int, int]] = {}

    # -- public facts ----------------------------------------------------------
    def vp(self, seat: int) -> int:
        return self.view["players"][seat]["visible_score"]

    def own_vp(self) -> int:
        """Own true VP (own hidden VP cards are known to the seat)."""
        return self.view["players"][self.me]["score"]

    def opponents(self) -> list[int]:
        return [s for s in range(self.n) if s != self.me]

    def leader(self) -> int:
        """Opponent with the highest public VP (lowest seat on ties)."""
        return max(self.opponents(), key=lambda s: (self.vp(s), -s))

    def is_threat(self, seat: int, margin: int = 2) -> bool:
        return self.vp(seat) >= self.target - margin

    def hand(self, seat: int) -> dict[str, float]:
        if seat == self.me:
            return {r: self.view["you"]["resources"][r] for r in R}
        return dict(self.neg.tracker.expected(seat))

    def context(self, seat: int):
        if seat not in self._contexts:
            self._contexts[seat] = self.neg.context_for(self.obs, seat)
        return self._contexts[seat]

    def score(self, seat: int, hand: dict) -> tuple[int, int]:
        key = (seat, tuple(round(hand[r], 6) for r in R))
        if key not in self._scores:
            self._scores[key] = self.context(seat).score(hand)
        return self._scores[key]

    def gain(self, seat: int, give: dict, get: dict) -> float:
        """Scalar ETB gain of ``seat`` from giving ``give`` and getting ``get`` (a tracked hand is raised to
        hold what it gives, as trade_theories.partner_gain does)."""
        hand = self.hand(seat)
        if seat != self.me:
            for r, k in give.items():
                hand[r] = max(hand[r], k)
        return scalar(self.score(seat, hand)) - scalar(self.score(seat, _apply(hand, norm(give), norm(get))))

    def plausible(self, seat: int, receive: dict, give: dict, *, ttb_check: bool = False) -> bool:
        """Public prediction that ``seat`` could accept me giving ``give`` for ``receive``: its expected hand
        holds the request and I am not a threat (TTB's rule); with ``ttb_check`` also TTB on its expected
        hand improves."""
        if self.is_threat(self.me):
            return False
        expected = self.hand(seat)
        if any(int(expected[r] + 1e-9) < k for r, k in receive.items()):
            return False
        if ttb_check:
            before = self.score(seat, expected)
            return self.score(seat, _apply(expected, norm(receive), norm(give))) < before
        return True


# --------------------------------------------------------------------------- swap valuers

class EtbValuer:
    """Per-seat scalar ETB gain (turns saved); non-parties 0."""

    name = "etb"

    def value(self, pv: PointView, seat: int, give: dict, get: dict, partner: int) -> dict[int, float]:
        out = {s: 0.0 for s in range(pv.n)}
        out[seat] = pv.gain(seat, give, get)
        out[partner] = pv.gain(partner, get, give)
        return out


class RaceValuer:
    """Race estimate of win chances from ETB pace.

    Seat j needs ``R_j = target - VP_j`` more VP (own true VP for the viewer, public VP for others). Its
    time to target in game rolls is ``T_j = e1_j + (R_j - 1) * e0_j``: ``e1`` = ETB of its best VP target
    (city / settlement / route+settlement) from its (tracked) hand, ``e0`` = the same from an empty hand
    (steady pace per further VP). Each roll-count is a sum of roughly geometric waits, approximated as
    ``Normal(mean, VAR_PER_ROLL * mean + 1)``. ``W_j = P(T_j < min_k T_k)`` on a grid (normalised to 1).
    """

    name = "race"
    VAR_PER_ROLL = 1.0
    GRID = 0.5

    def times(self, pv: PointView, hands: dict[int, dict] | None = None) -> list[tuple[float, float]]:
        out = []
        for s in range(pv.n):
            ctx = pv.context(s)
            hand = (hands or {}).get(s) or pv.hand(s)
            vp = pv.own_vp() if s == pv.me else pv.vp(s)
            need = max(0, pv.target - vp)
            vp_targets = [t for t in ctx.targets if t.name in VP_TARGETS]
            if need == 0:
                out.append((0.0, 0.25))
                continue
            if not vp_targets:
                out.append((float(ctx.cap) * need, ctx.cap * need))
                continue
            e1 = min(etb(hand, ctx.production, t.cost, ctx.rates, ctx.cap, ctx.wild) for t in vp_targets)
            e0 = max(1, min(etb({r: 0 for r in R}, ctx.production, t.cost, ctx.rates, ctx.cap, ctx.wild)
                            for t in vp_targets))
            mean = e1 + (need - 1) * e0 + 0.5
            out.append((mean, self.VAR_PER_ROLL * mean + 1.0))
        return out

    def win(self, pv: PointView, hands: dict[int, dict] | None = None) -> list[float]:
        return race_win(self.times(pv, hands), self.GRID)

    def value(self, pv: PointView, seat: int, give: dict, get: dict, partner: int) -> dict[int, float]:
        before = self.win(pv)
        hs, hp = pv.hand(seat), pv.hand(partner)
        for r, k in give.items():
            hs[r] = max(hs[r], k)
        for r, k in get.items():
            hp[r] = max(hp[r], k)
        after = self.win(pv, {seat: _apply(hs, norm(give), norm(get)), partner: _apply(hp, norm(get), norm(give))})
        return {s: after[s] - before[s] for s in range(pv.n)}


@lru_cache(maxsize=200000)
def _race_cached(params: tuple, grid: float) -> tuple:
    n = len(params)
    horizon = max(m + 6 * math.sqrt(v) for m, v in params) + 1
    steps = int(horizon / grid) + 2
    win = [0.0] * n
    def cdf(x, m, v):
        return 0.5 * (1 + math.erf((x - m) / math.sqrt(2 * v)))
    prev = [cdf(0.0, m, v) for m, v in params]   # mass below 0 counts as "at 0"
    # survival of each seat at the start of each cell; mass of each seat in the cell
    for i in range(1, steps + 1):
        t = i * grid
        cur = [cdf(t, m, v) for m, v in params]
        mass = [cur[j] - prev[j] if i > 1 else cur[j] for j in range(n)]
        surv = [1 - cur[j] + 0.5 * mass[j] for j in range(n)]   # mid-cell survival (ties split)
        for j in range(n):
            if mass[j] <= 0:
                continue
            p = mass[j]
            for k in range(n):
                if k != j:
                    p *= surv[k]
            win[j] += p
        prev = cur
    total = sum(win) or 1.0
    return tuple(w / total for w in win)


def race_win(times: list[tuple[float, float]], grid: float = 0.5) -> list[float]:
    params = tuple((round(m, 3), round(v, 3)) for m, v in times)
    return list(_race_cached(params, grid))


# --------------------------------------------------------------------------- rule context

class RuleContext:
    """A PointView plus the valuers; caches the per-swap values the rules share."""

    def __init__(self, pv: PointView, fitted: dict | None = None):
        self.pv = pv
        self.etb = EtbValuer()
        self.race = RaceValuer()
        self.fitted = fitted
        self._cache: dict = {}

    def mine(self, give: dict, receive: dict) -> float:
        key = ("mine", offer_key(give, receive))
        if key not in self._cache:
            self._cache[key] = self.pv.gain(self.pv.me, give, receive)
        return self._cache[key]

    def theirs(self, partner: int, give: dict, receive: dict) -> float:
        """Partner's gain when I give ``give`` and receive ``receive``."""
        key = ("theirs", partner, offer_key(give, receive))
        if key not in self._cache:
            self._cache[key] = self.pv.gain(partner, receive, give)
        return self._cache[key]

    def race_delta(self, give: dict, receive: dict, partner: int) -> float:
        key = ("race", partner, offer_key(give, receive))
        if key not in self._cache:
            self._cache[key] = self.race.value(self.pv, self.pv.me, give, receive, partner)[self.pv.me]
        return self._cache[key]

    def fitted_delta(self, give: dict, receive: dict, partner: int) -> float:
        return predict_fitted(self.fitted, self.features(give, receive, partner))

    def features(self, give: dict, receive: dict, partner: int) -> dict[str, float]:
        pv = self.pv
        return swap_features(self.mine(give, receive), self.theirs(partner, give, receive),
                             pv.vp(partner) - pv.own_vp(), partner == pv.leader() and pv.vp(partner) >= pv.own_vp(),
                             phase_of(pv))

    def own_before(self):
        return self.pv.score(self.pv.me, self.pv.hand(self.pv.me))

    def own_after(self, give, receive):
        return self.pv.score(self.pv.me, _apply(self.pv.hand(self.pv.me), norm(give), norm(receive)))


def phase_of(pv: PointView) -> str:
    """Game phase from the highest public VP (own true VP included) relative to the target."""
    top = max([pv.own_vp()] + [pv.vp(s) for s in pv.opponents()])
    frac = top / pv.target
    return "early" if frac < 0.4 else "mid" if frac < 0.7 else "late"


PHASES = ("early", "mid", "late")


def swap_features(g_self: float, g_partner: float, gap: float, leader: bool, phase: str) -> dict[str, float]:
    """Regressors for the fitted-lambda model (see trade_bank_score.fit_lambda)."""
    return {"const": 1.0, "g_self": g_self, "g_partner": g_partner, "g_partner_x_gap": g_partner * gap,
            "g_partner_x_leader": g_partner * float(leader),
            "mid": float(phase == "mid"), "late": float(phase == "late"),
            "g_partner_x_mid": g_partner * float(phase == "mid"), "g_partner_x_late": g_partner * float(phase == "late")}


def predict_fitted(fitted: dict | None, x: dict[str, float]) -> float:
    if not fitted:
        raise ValueError("rule T1-fitted needs fitted coefficients (trade_bank_score fit)")
    coef = fitted["coef"]
    return sum(c * x.get(k, 0.0) for k, c in coef.items())


# --------------------------------------------------------------------------- candidate swaps

def ttb_negotiator(pv: PointView) -> TurnsToBuildNegotiator:
    ttb = TurnsToBuildNegotiator(seafarers=pv.seafarers)
    ttb.nonknight_plays = pv.neg.nonknight_plays
    return ttb


def ttb_candidates(pv: PointView) -> tuple[list[tuple[dict, dict]], Any, int]:
    """TTB's candidate offers for the current target (and the target and its ETB)."""
    ttb = ttb_negotiator(pv)
    hand = pv.hand(pv.me)
    context = ttb.context(pv.obs)
    target, distance = context.target(hand)
    if target is None or distance == 0:
        return [], target, distance
    return list(ttb.candidate_offers(hand, target)), target, distance


def generous_candidates(pv: PointView, target) -> list[tuple[dict, dict]]:
    return list(TheoryNegotiator(generous=True).generous_offers(pv.hand(pv.me), target))


def proposal_offer_pool(pv: PointView) -> list[tuple[dict, dict]]:
    """The bank/live proposal universe: legal small swaps plus T4's 3-for-1 offers when far away."""
    hand = pv.hand(pv.me)
    _, target, distance = ttb_candidates(pv)
    pool = enumerate_swaps(hand)
    if target is not None and distance >= 3:
        seen = {offer_key(*offer) for offer in pool}
        pool += [offer for offer in generous_candidates(pv, target) if offer_key(*offer) not in seen]
    return pool


def select_proposal_offers(ctx: RuleContext, pool: list[tuple[dict, dict]], acceptable,
                           extra_limit: int = 4) -> tuple[list[tuple[dict, dict]], dict]:
    """Bank candidate selection shared by extraction and live play.

    Every registered public rule's choice is retained, then the best remaining acceptable offers by own ETB
    gain are added. ``acceptable(give, receive)`` supplies either extraction's exact responders or the live
    tracker's public plausibility model.
    """
    choices = {name: rule.choose(ctx, pool) for name, rule in proposer_rules().items()}
    offers: list[tuple[dict, dict]] = []
    seen = set()

    def add(offer):
        key = offer_key(*offer)
        if key not in seen:
            seen.add(key)
            offers.append(({r: k for r, k in offer[0].items() if k},
                           {r: k for r, k in offer[1].items() if k}))

    for choice in choices.values():
        if choice is not None:
            add(choice[:2])
    acceptable_offers = [offer for offer in pool if acceptable(*offer)]
    acceptable_offers.sort(key=lambda offer: (-ctx.mine(*offer), sum(offer[0].values()), offer_key(*offer)))
    extras = 0
    for offer in acceptable_offers:
        if extras >= extra_limit:
            break
        if offer_key(*offer) not in seen:
            add(offer)
            extras += 1
    return offers, choices


def enumerate_swaps(hand: dict[str, int]) -> list[tuple[dict, dict]]:
    """Every legal 1-for-1, 2-for-1 and 2-for-2 swap from ``hand`` (give held, sides disjoint)."""
    held = [r for r in R if hand[r] > 0]
    gives1 = [{r: 1} for r in held]
    gives2 = [dict(Counter(c)) for c in combinations_with_replacement(R, 2)
              if all(hand[r] >= k for r, k in Counter(c).items())]
    gets1 = [{r: 1} for r in R]
    gets2 = [dict(Counter(c)) for c in combinations_with_replacement(R, 2)]
    out = []
    for gives, gets in ((gives1, gets1), (gives2, gets1), (gives2, gets2)):
        for g in gives:
            for t in gets:
                if not set(g) & set(t):
                    out.append((g, t))
    return out


def in_set(offer: tuple[dict, dict], pool: Iterable[tuple[dict, dict]]) -> bool:
    key = offer_key(*offer)
    return any(offer_key(*o) == key for o in pool)


# --------------------------------------------------------------------------- proposer rules

def _recipients(pv: PointView) -> list:
    return ["all"] + pv.opponents()


class ProposerRule:
    name = "base"

    def choose(self, ctx: RuleContext, offers: list[tuple[dict, dict]]) -> tuple[dict, dict, Any] | None:
        raise NotImplementedError


class TTBProposer(ProposerRule):
    """TTB: among TTB's candidate offers, the strictly improving one with the best (after, given), to all."""
    name = "ttb"

    def choose(self, ctx, offers):
        cands, target, distance = ttb_candidates(ctx.pv)
        before, best = ctx.own_before(), None
        for give, receive in offers:
            if not in_set((give, receive), cands):
                continue
            after = ctx.own_after(give, receive)
            if after < before:
                rank = (after, n_cards(give), offer_key(give, receive))
                if best is None or rank < best[0]:
                    best = (rank, give, receive)
        return None if best is None else (best[1], best[2], "all")


class RelativeProposer(ProposerRule):
    """T1 proposing (trade_theories, T1 without T2): over TTB's candidates with my gain > 0 and recipients
    {all, each opponent}, maximise my gain - max over plausible acceptors of lambda_o x their gain.

    ``lam(ctx, o)`` gives the partner weight; ``pool`` "ttb" (TTB's candidates) or "all" (every offer)."""

    def __init__(self, name: str, lam, pool: str = "ttb"):
        self.name, self.lam, self.pool = name, lam, pool

    def choose(self, ctx, offers):
        pv = ctx.pv
        cands, _, distance = ttb_candidates(pv)
        if self.pool == "ttb" and not cands:
            return None
        threat = pv.is_threat(pv.me)
        best = None
        for give, receive in offers:
            if self.pool == "ttb" and not in_set((give, receive), cands):
                continue
            mine = ctx.mine(give, receive)
            if mine <= 0:
                continue
            base_key = offer_key(give, receive)
            for to in _recipients(pv):
                responders = pv.opponents() if to == "all" else [to]
                penalties = [self.lam(ctx, o) * ctx.theirs(o, give, receive) for o in responders
                             if not threat and pv.plausible(o, receive, give)]
                if not penalties:
                    continue
                value = mine - max(penalties)
                if value <= 0:
                    continue
                key = base_key if to == "all" else base_key + (to,)
                rank = (-value, n_cards(give), key)
                if best is None or rank < best[0]:
                    best = (rank, give, receive, to)
        return None if best is None else best[1:]


def t1_lambda(lam0: float):
    def lam(ctx: RuleContext, o: int) -> float:
        gap = ctx.pv.vp(o) - ctx.pv.vp(ctx.pv.me)   # public VP both sides, as TheoryNegotiator.lam
        return lam0 * (1 + max(0, gap) / 2)
    return lam


def leader_lambda(lam0: float):
    """C: relative only against the leader or a seat within 2 VP of the target."""
    def lam(ctx: RuleContext, o: int) -> float:
        pv = ctx.pv
        dangerous = (o == pv.leader() and pv.vp(o) >= pv.vp(pv.me)) or pv.vp(o) >= pv.target - 2
        return lam0 if dangerous else 0.0
    return lam


class ValueProposer(ProposerRule):
    """Maximise a per-swap value over every offer and recipient (worst case over plausible acceptors);
    offer only if the value is positive. ``fn(ctx, give, receive, partner) -> value``."""

    def __init__(self, name: str, fn, require_own_gain: bool = True):
        self.name, self.fn, self.require_own_gain = name, fn, require_own_gain

    def choose(self, ctx, offers, exclude=()):
        pv = ctx.pv
        threat = pv.is_threat(pv.me)
        excluded = set(exclude)
        best = None
        for give, receive in offers:
            if self.require_own_gain and ctx.mine(give, receive) <= 0:
                continue
            base_key = offer_key(give, receive)
            for to in _recipients(pv):
                responders = pv.opponents() if to == "all" else [to]
                values = [self.fn(ctx, give, receive, o) for o in responders
                          if not threat and pv.plausible(o, receive, give)]
                if not values:
                    continue
                value = min(values)
                if value <= 0:
                    continue
                key = base_key if to == "all" else base_key + (to,)
                if key in excluded:
                    continue
                rank = (-value, n_cards(give), key)
                if best is None or rank < best[0]:
                    best = (rank, give, receive, to)
        return None if best is None else best[1:]


def _b_value(ctx, give, receive, o):
    """B: my ETB gain minus the sum over all opponents' gains (only the partner's is non-zero)."""
    return ctx.mine(give, receive) - ctx.theirs(o, give, receive)


def _w_value(ctx, give, receive, o):
    return ctx.race_delta(give, receive, o)


def _fitted_value(ctx, give, receive, o):
    return ctx.fitted_delta(give, receive, o)


class TrailingProposer(ProposerRule):
    """D: TTB's offer; when two or more opponents are predicted to accept (tracked hand holds the request
    and TTB on it improves), address it to the trailing one (lowest public VP)."""
    name = "D"

    def choose(self, ctx, offers):
        choice = TTBProposer().choose(ctx, offers)
        if choice is None:
            return None
        give, receive, _ = choice
        pv = ctx.pv
        likely = [o for o in pv.opponents() if pv.plausible(o, receive, give, ttb_check=True)]
        if len(likely) >= 2:
            return give, receive, min(likely, key=lambda o: (pv.vp(o), o))
        return choice


class BuildNowProposer(ProposerRule):
    """F (proposing): among TTB's improving candidates prefer one that makes my best target affordable
    now (min ETB 0 after the trade); otherwise TTB's offer."""
    name = "F"

    def choose(self, ctx, offers):
        cands, _, _ = ttb_candidates(ctx.pv)
        before, best = ctx.own_before(), None
        for give, receive in offers:
            if not in_set((give, receive), cands):
                continue
            after = ctx.own_after(give, receive)
            if after < before and after[0] == 0:
                rank = (after, n_cards(give), offer_key(give, receive))
                if best is None or rank < best[0]:
                    best = (rank, give, receive)
        if best is not None:
            return best[1], best[2], "all"
        return TTBProposer().choose(ctx, offers)


class GenerousProposer(ProposerRule):
    """G (T4): when the target's ETB >= 3 also consider 3-for-1 / 2-for-2 surplus offers; the best
    min-ETB, then the most generous. (T4's "my last offer was refused" condition is not available at a
    bank point and is dropped.)"""
    name = "G"

    def choose(self, ctx, offers):
        pv = ctx.pv
        cands, target, distance = ttb_candidates(pv)
        if not cands or distance < 3:
            return TTBProposer().choose(ctx, offers)
        pool = cands + generous_candidates(pv, target)
        before, best = ctx.own_before(), None
        for give, receive in offers:
            if not in_set((give, receive), pool):
                continue
            after = ctx.own_after(give, receive)
            if after < before:
                rank = (after[0], -n_cards(give), after[1], offer_key(give, receive))
                if best is None or rank < best[0]:
                    best = (rank, give, receive)
        return None if best is None else (best[1], best[2], "all")


# --------------------------------------------------------------------------- acceptor rules

class AcceptorRule:
    name = "base"

    def accept(self, ctx: RuleContext, give: dict, get: dict, partner: int) -> bool:
        """``give``/``get`` are the acceptor's sides; ``partner`` is the proposer."""
        raise NotImplementedError

    @staticmethod
    def _basic(ctx, give, partner) -> bool:
        pv = ctx.pv
        hand = pv.hand(pv.me)
        return all(hand[r] >= k for r, k in give.items()) and not pv.is_threat(partner)


class TTBAcceptor(AcceptorRule):
    name = "ttb"

    def accept(self, ctx, give, get, partner):
        if not self._basic(ctx, give, partner):
            return False
        return ctx.own_after(give, get) < ctx.own_before()


class RelativeAcceptor(AcceptorRule):
    """T1 / C acceptor: my gain > 0 and my gain > lambda_p x partner gain."""

    def __init__(self, name, lam):
        self.name, self.lam = name, lam

    def accept(self, ctx, give, get, partner):
        if not self._basic(ctx, give, partner):
            return False
        mine = ctx.mine(give, get)
        return mine > 0 and mine > self.lam(ctx, partner) * ctx.theirs(partner, give, get)


class ValueAcceptor(AcceptorRule):
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def accept(self, ctx, give, get, partner):
        if not self._basic(ctx, give, partner):
            return False
        return self.fn(ctx, give, get, partner) > 0


class BottleneckAcceptor(AcceptorRule):
    """F (accepting): TTB, but never give the leader (highest public VP, at least mine) a resource its
    current best target lacks (from its tracked hand)."""
    name = "F"

    def accept(self, ctx, give, get, partner):
        pv = ctx.pv
        if partner == pv.leader() and pv.vp(partner) >= pv.vp(pv.me):
            hand = pv.hand(partner)
            target, _ = pv.context(partner).target(hand)
            if target is not None and any(give.get(r, 0) and hand[r] + 1e-9 < target.cost.get(r, 0) for r in R):
                return False
        return TTBAcceptor().accept(ctx, give, get, partner)


def _b_accept(ctx, give, get, partner):
    return ctx.mine(give, get) if ctx.mine(give, get) <= 0 else ctx.mine(give, get) - ctx.theirs(partner, give, get)


# --------------------------------------------------------------------------- registry

def proposer_rules(fitted: dict | None = None) -> dict[str, ProposerRule]:
    rules = {
        "ttb": TTBProposer(),
        "t1l05": RelativeProposer("t1l05", t1_lambda(0.5)),
        "t1l10": RelativeProposer("t1l10", t1_lambda(1.0)),
        "A": RelativeProposer("A", t1_lambda(0.5)),
        "B": ValueProposer("B", _b_value),
        "C": RelativeProposer("C", leader_lambda(1.0)),
        "D": TrailingProposer(),
        "F": BuildNowProposer(),
        "G": GenerousProposer(),
        "W": ValueProposer("W", _w_value, require_own_gain=False),
    }
    if fitted:
        rules["t1fit"] = ValueProposer("t1fit", _fitted_value, require_own_gain=False)
    return rules


def acceptor_rules(fitted: dict | None = None) -> dict[str, AcceptorRule]:
    rules = {
        "ttb": TTBAcceptor(),
        "t1l05": RelativeAcceptor("t1l05", t1_lambda(0.5)),
        "t1l10": RelativeAcceptor("t1l10", t1_lambda(1.0)),
        "A": TTBAcceptor(),
        "B": ValueAcceptor("B", _b_accept),
        "C": RelativeAcceptor("C", leader_lambda(1.0)),
        "D": TTBAcceptor(),
        "F": BottleneckAcceptor(),
        "G": TTBAcceptor(),
        "W": ValueAcceptor("W", lambda ctx, give, get, p: ctx.race_delta(give, get, p)),
    }
    if fitted:
        rules["t1fit"] = ValueAcceptor("t1fit", lambda ctx, give, get, p: ctx.fitted_delta(give, get, p))
    return rules


def load_fitted(path) -> dict | None:
    try:
        with open(path) as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None
