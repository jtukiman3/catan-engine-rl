"""Opt-in trading theories on top of ``TurnsToBuildNegotiator`` (TTB). See docs/benchmarks/trade-theories-2026-12-02.md.

``TheoryNegotiator`` is a TTB subclass; with every flag off it *is* TTB (it defers to the parent's
``respond``/``propose``), so the baseline stays byte-identical. Flags, combinable:

* ``relative=λ0`` (T1, relative advantage): a trade's value is my gain minus λ_p × the partner's gain,
  gain = drop in the scalar ``min ETB + 0.5 × second-best ETB``; λ_p = λ0 × (1 + max(0, VP_p − VP_me)/2)
  on public VP. The partner's gain uses the same ETB machinery on the partner's public production,
  ports and targets and the tracker's estimated hand (T2's ``HandTracker``). Accept iff my gain > 0
  and my gain > λ_p × partner gain (and TTB's threat rule). Propose the (offer, recipient) maximising
  my gain − λ_p × partner gain over the plausible acceptors (worst case; with ``acceptance`` the
  acceptance-weighted expectation).
* ``acceptance=True`` (T2, acceptance-aware proposals): model each opponent as a TTB responder on
  sampled hands from the tracker; rank offers by P(some opponent accepts) × my gain; ties prefer
  smaller giveaways; skip offers nobody is predicted to accept.
* ``embargo=True`` (T3, leader embargo): refuse offers from, and never offer to, the opponent with the
  highest public VP when it is ≥ mine + 1 (offers are then addressed to one non-embargoed seat).
* ``generous=True`` (T4): when the current target's ETB ≥ 3 and my last offer was refused, also offer
  up to 3 surplus cards for 1, or 2 surplus for 2 missing cards, preferring the most generous offer
  among those with the best min ETB.

Everything reads only the acting seat's observation (own hand, public board, public counts and the
public event window); the tracker's information boundary is tested by re-dealing hidden state.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, combinations_with_replacement
import random
from typing import Any, Iterable

from .seafarers import RESOURCE_NAMES
from .trader import (COSTS, Decision, TradeWrapper, TurnsToBuildNegotiator, _Context, _apply, _view,
                     _remaining_development_upper, expected_production, gold_production, is_supported,
                     offer_key, possible_targets, seafarers_targets)

R = RESOURCE_NAMES
SECOND_WEIGHT = 0.5   # scalar ETB = min + SECOND_WEIGHT * second-best
SAMPLES = 8           # tracker hand samples per opponent for the responder model


def scalar(score: tuple[int, int]) -> float:
    return score[0] + SECOND_WEIGHT * score[1]


# --------------------------------------------------------------------------- hand tracker

class HandTracker:
    """Public-information estimate of each seat's resource hand, as expected counts per resource.

    Reads only ``visible_events`` (material changes; identity-hidden changes carry only a count),
    each seat's ``public_hand_count`` and the viewer's own hand. Exact deltas (production, builds,
    bank/port and player trades, visible monopoly/plenty) apply directly. A hidden loss (another
    seat's discard, a steal) removes cards in proportion to the current estimate; a hidden gain in the
    same event (the thief) receives the removed expected composition. If an exact loss exceeds the
    estimate, the shortfall is taken proportionally from the seat's other resources (an earlier hidden
    loss was misattributed). Totals are reconciled to ``public_hand_count`` after each update, and a
    gap in the event window (missed events) is counted in ``gaps`` and repaired the same way.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.hands: list[dict[str, float]] | None = None
        self.last_event = -1
        self.hidden_events = 0
        self.gaps = 0

    def update(self, view: dict[str, Any]) -> None:
        players = view["players"]
        if self.hands is None:
            self.hands = [{r: 0.0 for r in R} for _ in players]
        start = view.get("history_start_step")
        if start is not None and self.last_event >= 0 and start > self.last_event + 1:
            self.gaps += 1
        for event in view.get("visible_events", []):
            if event["step"] <= self.last_event:
                continue
            self._apply_event(event)
            self.last_event = event["step"]
        me = view["you"]["id"]
        self.hands[me] = {r: float(view["you"]["resources"][r]) for r in R}
        for player in players:
            if player["id"] != me:
                self._reconcile(player["id"], player["public_hand_count"])

    def _apply_event(self, event: dict[str, Any]) -> None:
        removed = {r: 0.0 for r in R}
        gains = []
        for change in event.get("material_changes", []):
            seat = change["player"]
            if change.get("identity_visible") and "materials" in change:
                for r, n in change["materials"].items():
                    if r in R and n:
                        self._exact(seat, r, n)
            elif change.get("count_delta", 0) < 0:
                self.hidden_events += 1
                taken = self._remove_proportional(seat, -change["count_delta"])
                for r in R:
                    removed[r] += taken[r]
            elif change.get("count_delta", 0) > 0:
                self.hidden_events += 1
                gains.append((seat, change["count_delta"]))
        total_removed = sum(removed.values())
        for seat, count in gains:
            if total_removed > 1e-9:
                for r in R:
                    self.hands[seat][r] += removed[r] * count / total_removed
            else:  # an unknown gain with no matching loss: uniform over resources
                for r in R:
                    self.hands[seat][r] += count / len(R)

    def _exact(self, seat: int, r: str, n: int) -> None:
        hand = self.hands[seat]
        hand[r] += n
        if hand[r] < 0:
            shortfall, hand[r] = -hand[r], 0.0
            self._remove_proportional(seat, shortfall, exclude=r)

    def _remove_proportional(self, seat: int, count: float, exclude: str | None = None) -> dict[str, float]:
        hand = self.hands[seat]
        pool = {r: v for r, v in hand.items() if r != exclude and v > 0}
        total = sum(pool.values())
        taken = {r: 0.0 for r in R}
        if total <= 1e-9:
            return taken
        share = min(1.0, count / total)
        for r, v in pool.items():
            taken[r] = v * share
            hand[r] = v - taken[r]
        return taken

    def _reconcile(self, seat: int, count: int) -> None:
        hand = self.hands[seat]
        total = sum(hand.values())
        if abs(total - count) < 1e-6:
            return
        if total > 1e-9 and count > 0:
            scale = count / total
            for r in R:
                hand[r] *= scale
        else:
            for r in R:
                hand[r] = count / len(R)

    def expected(self, seat: int) -> dict[str, float]:
        return dict(self.hands[seat])

    def samples(self, seat: int, k: int, rng: random.Random) -> list[dict[str, int]]:
        """Integer hands consistent with the estimate: whole parts fixed, the remaining cards drawn by
        the fractional parts (sampling without regard to order). Deterministic given ``rng``."""
        hand = self.hands[seat]
        base = {r: int(hand[r] + 1e-9) for r in R}
        weights = [max(0.0, hand[r] - base[r]) for r in R]
        extra = int(round(sum(hand.values()))) - sum(base.values())
        out = []
        for _ in range(k):
            drawn = dict(base)
            w = list(weights)
            for _ in range(max(0, extra)):
                if sum(w) <= 1e-9:
                    break
                r_index = rng.choices(range(len(R)), weights=w)[0]
                drawn[R[r_index]] += 1
                w[r_index] = max(0.0, w[r_index] - 1.0)
            out.append(drawn)
        return out


# --------------------------------------------------------------------------- public opponent model

def port_rates(view: dict[str, Any], seat: int) -> dict[str, int]:
    """Bank rates of any seat from public geometry: ports whose vertex holds that seat's building."""
    rates = {r: 4 for r in R}
    buildings = view["buildings"]
    for port in view["layout"].get("ports", []):
        if not any((b := buildings.get(v)) and b["owner"] == seat for v in port["vertices"]):
            continue
        resource = port["resource"].upper() if port["resource"] else None
        for r in R:
            if resource is None or resource == r:
                rates[r] = min(rates[r], port["ratio"])
    return rates


def _scalar_gain(context: _Context, hand: dict, give: dict, receive: dict) -> float:
    return scalar(context.score(hand)) - scalar(context.score(_apply(hand, give, receive)))


class TheoryNegotiator(TurnsToBuildNegotiator):
    """TTB plus the opt-in theories T1-T4 (module docstring). All flags off = TTB exactly."""

    def __init__(self, *, relative: float | None = None, acceptance: bool = False, embargo: bool = False,
                 generous: bool = False, responder_margin: int = 2, **kwargs):
        if relative is not None and not (isinstance(relative, (int, float)) and relative >= 0):
            raise ValueError("relative (lambda0) must be a non-negative number or None")
        self.relative, self.acceptance, self.embargo, self.generous = relative, acceptance, embargo, generous
        self.responder_margin = responder_margin
        self.tracker = HandTracker()
        super().__init__(**kwargs)

    @property
    def tracking(self) -> bool:
        return self.relative is not None or self.acceptance

    @property
    def active(self) -> bool:
        return self.tracking or self.embargo or self.generous

    def reset(self) -> None:
        super().reset()
        self.tracker.reset()
        self._seen_trade_event = -1
        self._my_offer_open = False
        self._last_refused = False
        self.telemetry = Counter()

    def observe(self, observation: dict[str, Any]) -> None:
        super().observe(observation)  # resets (tracker included) on a new game
        view = _view(observation)
        me = view["you"]["id"]
        for event in view.get("visible_events", []):
            if event["step"] <= self._seen_trade_event:
                continue
            self._seen_trade_event = event["step"]
            kind = event.get("action", {}).get("type")
            if kind == "propose_trade" and event["actor"] == me:
                self._my_offer_open = True  # an earlier open offer of mine was refused; this one is now "last"
            elif kind == "accept_trade" and self._my_offer_open:
                self._my_offer_open, self._last_refused = False, False
            elif kind != "reject_trade" and self._my_offer_open:
                self._my_offer_open, self._last_refused = False, True
        if self.tracking:
            self.tracker.update(view)

    def last_offer_refused(self, view: dict[str, Any]) -> bool:
        # An offer still "open" with no pending trade has been answered by rejections only.
        return self._last_refused or (self._my_offer_open and view.get("pending_trade") is None)

    # -- public helpers -------------------------------------------------------
    def context_for(self, observation: dict[str, Any], seat: int) -> _Context:
        """The TTB context of any seat from public information (own context for the viewer)."""
        view = _view(observation)
        if seat == view["you"]["id"]:
            return self.context(observation)
        available = _remaining_development_upper(view, self.nonknight_plays) > 0
        if is_supported(view):
            return _Context(expected_production(view, seat), port_rates(view, seat),
                            possible_targets(view, seat, development_available=available), self.cap)
        return _Context(expected_production(view, seat), port_rates(view, seat),
                        seafarers_targets(view, seat, development_available=available), self.cap,
                        gold_production(view, seat))

    def embargoed(self, view: dict[str, Any]) -> int | None:
        """The opponent with the highest public VP, if it is >= mine + 1 (lowest seat on ties)."""
        if not self.embargo:
            return None
        me = view["you"]["id"]
        mine = view["players"][me]["visible_score"]
        others = [p for p in view["players"] if p["id"] != me]
        leader = max(others, key=lambda p: (p["visible_score"], -p["id"]))
        return leader["id"] if leader["visible_score"] >= mine + 1 else None

    def lam(self, view: dict[str, Any], partner: int) -> float:
        me = view["you"]["id"]
        gap = view["players"][partner]["visible_score"] - view["players"][me]["visible_score"]
        return self.relative * (1 + max(0, gap) / 2)

    def partner_gain(self, observation: dict[str, Any], partner: int, partner_give: dict, partner_get: dict,
                     hand: dict | None = None) -> float:
        """Scalar ETB gain of ``partner`` from giving ``partner_give`` and getting ``partner_get``, on its
        tracked (expected) hand, raised where needed so it holds what it gives."""
        hand = dict(self.tracker.expected(partner) if hand is None else hand)
        for r, n in partner_give.items():
            hand[r] = max(hand[r], n)
        return _scalar_gain(self.context_for(observation, partner), hand,
                            {r: partner_give.get(r, 0) for r in R}, {r: partner_get.get(r, 0) for r in R})

    # -- responding ------------------------------------------------------------
    def respond(self, observation: dict[str, Any]) -> Decision:
        if not (self.relative is not None or self.embargo):
            return super().respond(observation)
        view = _view(observation)
        trade = view.get("pending_trade")
        me = view["you"]["id"]
        if not trade or trade["from"] == me:
            return Decision(False, "no offer to answer")
        if trade["to"] != "all" and trade["to"] != me:
            return Decision(False, "offer addressed to another seat")
        my_give, my_get = trade["receive"], trade["give"]
        if any(n and k not in R for side in (my_give, my_get) for k, n in side.items()):
            return Decision(False, "non-resource cards")
        my_give = {r: my_give.get(r, 0) for r in R}
        my_get = {r: my_get.get(r, 0) for r in R}
        hand = dict(view["you"]["resources"])
        if any(my_give[r] > hand[r] for r in R):
            return Decision(False, "lacking cards")
        if self.embargoed(view) == trade["from"]:
            return Decision(False, "leader embargo")
        if self.is_threat(view, trade["from"]):
            return Decision(False, "proposer is a threat")
        context = self.context(observation)
        before = context.score(hand)
        after = context.score(_apply(hand, my_give, my_get))
        if self.relative is None:  # T3 only: TTB's rule otherwise
            return Decision(after < before, "improves" if after < before else "no improvement", before, after)
        mine = scalar(before) - scalar(after)
        theirs = self.partner_gain(observation, trade["from"], my_get, my_give)
        weight = self.lam(view, trade["from"])
        self.telemetry["responses_relative"] += 1
        if mine > 0 and mine > weight * theirs:
            self.telemetry["accept_partner_gain_x100"] += round(theirs * 100)
            return Decision(True, "relative gain", before, after)
        return Decision(False, "no own gain" if mine <= 0 else "partner gains more", before, after)

    # -- proposing -------------------------------------------------------------
    def generous_offers(self, hand: dict[str, int], target) -> Iterable[tuple[dict, dict]]:
        surplus = [r for r in R for _ in range(max(0, hand[r] - target.cost.get(r, 0)))]
        lacking = [r for r in R for _ in range(max(0, target.cost.get(r, 0) - hand[r]))]
        seen = set()
        for size in (3,):
            for give in combinations(surplus, size):
                for r in set(lacking):
                    key = (tuple(sorted(give)), (r,))
                    if key not in seen:
                        seen.add(key)
                        yield dict(Counter(give)), {r: 1}
        for give in combinations(surplus, 2):
            for receive in combinations(lacking, 2):
                key = (tuple(sorted(give)), tuple(sorted(receive)))
                if key not in seen:
                    seen.add(key)
                    yield dict(Counter(give)), dict(Counter(receive))

    def propose(self, observation: dict[str, Any], exclude: Iterable[tuple] = ()) -> dict[str, Any] | None:
        if not self.active:
            return super().propose(observation, exclude)
        view = _view(observation)
        me = view["you"]["id"]
        hand = {r: view["you"]["resources"][r] for r in R}
        context = self.context(observation)
        target, distance = context.target(hand)
        if target is None or distance == 0:
            return None
        before = context.score(hand)
        excluded = set(exclude)
        offers = list(self.candidate_offers(hand, target))
        generous_mode = self.generous and distance >= 3 and self.last_offer_refused(view)
        if generous_mode:
            offers += list(self.generous_offers(hand, target))
        banned = self.embargoed(view)
        opponents = [p["id"] for p in view["players"] if p["id"] != me]
        allowed = [o for o in opponents if o != banned]
        if banned is None:
            recipients: list = ["all"]
            if self.relative is not None:
                recipients += allowed
        elif self.tracking:
            recipients = list(allowed)
        else:  # T3 without a tracker: the non-embargoed opponent holding the most cards
            recipients = [max(allowed, key=lambda o: (view["players"][o]["public_hand_count"], -o))]
        model = None
        if self.tracking:   # T1 alone uses only the responder seats; T2 the sampled TTB responder model
            model = self._responder_model(observation) if self.acceptance else {o: None for o in opponents}
        best = None
        for give, receive in offers:
            base_key = offer_key(give, receive)
            after = context.score(_apply(hand, give, receive))
            mine = scalar(before) - scalar(after)
            if self.relative is not None:
                if mine <= 0:
                    continue
            elif not after < before:
                continue
            for to in recipients:
                key = base_key if to == "all" else base_key + (to,)
                if key in excluded:
                    continue
                given = sum(give.values())
                if model is None:  # T3 / T4 without a tracker: TTB's ordering (T4 mode: most generous first)
                    rank = (after[0], -given, after[1], key) if generous_mode else (after, given, key)
                else:
                    value = self._value(observation, model, give, receive, to, mine)
                    if value is None:
                        continue
                    rank = (-value, -given if generous_mode else given, key)
                if best is None or rank < best[0]:
                    best = (rank, give, receive, to)
        if best is None:
            return None
        self.telemetry["proposals_theory"] += 1
        offer = {"give": dict(best[1]), "receive": dict(best[2])}
        if best[3] != "all":
            offer["to"] = best[3]
        return offer

    def _value(self, observation, model, give, receive, to, mine) -> float | None:
        """Ranking value of offering (give, receive) to ``to`` (higher is better); None = do not offer."""
        view = _view(observation)
        me = view["you"]["id"]
        responders = sorted(model) if to == "all" else [to]   # the engine asks ascending seats, first accept wins
        if self.acceptance:
            value, none_yet = 0.0, 1.0
            for o in responders:
                p, gain = model[o](give, receive)
                term = mine if self.relative is None else mine - self.lam(view, o) * gain
                value += none_yet * p * term
                none_yet *= 1 - p
            if none_yet >= 1.0:
                return None   # nobody is predicted to accept
            if self.relative is None:
                return (1 - none_yet) * max(mine, 0.1)   # P(some accepts) x my gain (floored: TTB-improving offers stay eligible)
            return value if value > 0 else None
        # T1 without T2: worst case over plausible acceptors, i.e. responders whose expected hand holds the
        # requested cards and who would not reject me as a threat; offers nobody can take are not made.
        threat = view["players"][me]["visible_score"] >= view["scenario"]["target_score"] - self.responder_margin
        penalties = []
        for o in responders:
            expected = self.tracker.expected(o)
            if threat or any(int(expected[r] + 1e-9) < n for r, n in receive.items()):
                continue
            penalties.append(self.lam(view, o) * self.partner_gain(observation, o, receive, give))
        if not penalties:
            return None
        value = mine - max(penalties)
        return value if value > 0 else None

    def _responder_model(self, observation: dict[str, Any]):
        """Per opponent: f(give, receive) -> (P(accept) under TTB on sampled hands, mean scalar gain if
        accepting). Samples are seeded by the step, so decisions are a function of the observation."""
        view = _view(observation)
        me = view["you"]["id"]
        my_vp = view["players"][me]["visible_score"]
        threat = my_vp >= view["scenario"]["target_score"] - self.responder_margin
        rng = random.Random(observation.get("step", 0) * 7919 + me)
        model = {}
        for player in view["players"]:
            o = player["id"]
            if o == me:
                continue
            context = self.context_for(observation, o)
            hands = self.tracker.samples(o, SAMPLES, rng)
            befores = [context.score(h) for h in hands]

            def evaluate(give, receive, context=context, hands=hands, befores=befores):
                if threat:
                    return 0.0, 0.0
                accepted, gains = 0, []
                for h, b in zip(hands, befores):
                    if any(h[r] < n for r, n in receive.items()):
                        continue
                    a = context.score(_apply(h, receive, give))
                    if a < b:
                        accepted += 1
                        gains.append(scalar(b) - scalar(a))
                p = accepted / len(hands) if hands else 0.0
                return p, (sum(gains) / len(gains) if gains else 0.0)
            model[o] = evaluate
        return model


# --------------------------------------------------------------------------- scripted naive "human"

class NaiveHumanNegotiator(TurnsToBuildNegotiator):
    """Scripted human proxy: rejects every offer; once per turn offers a random 1-for-1 of a resource it
    holds at least 2 of, for a random resource it holds fewest of (ties random). Seeded per seat/turn."""

    def __init__(self, seed: int = 0, **kwargs):
        self.seed = seed
        super().__init__(seafarers=True, **kwargs)

    def respond(self, observation):
        return Decision(False, "naive human rejects")

    def propose(self, observation, exclude=()):
        view = _view(observation)
        hand = view["you"]["resources"]
        rng = random.Random(self.seed * 100003 + view["turn"])
        gives = [r for r in R if hand[r] >= 2]
        if not gives:
            return None
        give = rng.choice(gives)
        low = min(hand[r] for r in R if r != give)
        receive = rng.choice([r for r in R if r != give and hand[r] == low])
        if offer_key({give: 1}, {receive: 1}) in set(exclude):
            return None
        return {"give": {give: 1}, "receive": {receive: 1}}


# --------------------------------------------------------------------------- factories

ARMS: dict[str, dict[str, Any]] = {
    "ttb": {},
    "t1l025": {"relative": 0.25},
    "t1l05": {"relative": 0.5},
    "t1l10": {"relative": 1.0},
    "t1l20": {"relative": 2.0},
    "t2": {"acceptance": True},
    "t3": {"embargo": True},
    "t4": {"generous": True},
    "t1l10_t2": {"relative": 1.0, "acceptance": True},
    "t1l10_t4": {"relative": 1.0, "generous": True},
    "t2_t4": {"acceptance": True, "generous": True},
    "t1l10_t2_t4": {"relative": 1.0, "acceptance": True, "generous": True},
}


def make_theory_trader(seed: int, family: str, arm: str) -> TradeWrapper:
    flags = ARMS[arm]
    if family == "base":
        from .builder import builder_factory
        return TradeWrapper(builder_factory(seed), TheoryNegotiator(**flags))
    from .expansion_builder import seafarers_explore
    return TradeWrapper(seafarers_explore(seed), TheoryNegotiator(seafarers=True, **flags))


def naive_human(seed: int) -> TradeWrapper:
    """Base Builder (Base or Seafarers room bot by game) + the naive human negotiator, 1 offer per turn."""
    return TradeWrapper(_PerGame(seed), NaiveHumanNegotiator(seed), max_offers_per_turn=1)


class _PerGame:
    """Builds the room base policy for the game it sees (Base Builder or Seafarers explore)."""

    def __init__(self, seed):
        self.seed, self.policy = seed, None

    def choose_action(self, observation):
        if self.policy is None:
            if is_supported(_view(observation)):
                from .builder import builder_factory
                self.policy = builder_factory(self.seed)
            else:
                from .expansion_builder import seafarers_explore
                self.policy = seafarers_explore(self.seed)
        return self.policy.choose_action(observation)


def _factory(family: str, arm: str):
    def factory(seed: int) -> TradeWrapper:
        return make_theory_trader(seed, family, arm)
    factory.__name__ = f"{family}_{arm}"
    factory.__doc__ = f"{family} trader, arm {arm}: TheoryNegotiator(**{ARMS[arm]!r})"
    return factory


for _family in ("base", "sea"):
    for _arm in ARMS:
        globals()[f"{_family}_{_arm}"] = _factory(_family, _arm)
