"""SearchPolicyV3: Calibrated PUCT + Transpositions + Card-Combo Search + Upgraded Builder Priors.

Fixes the six structural bottlenecks of ``expansion_mcts.SearchPolicy`` (v2) while leaving v2 frozen:
1. Calibrated PUCT exploration (``c_puct=0.28`` matched to ``tanh(delta/10)`` scale) with softmax Builder priors
   instead of ``c=sqrt(2)`` + random unseen expansion.
2. State-digest transposition table sharing visit counts, Q-values, and cloned ``RustGame`` states across
   permuted build/trade orders (e.g., Road A -> Road B == Road B -> Road A).
3. Expanded ``SAFE_V3`` action set: includes ``promote_knight`` plus deterministic card-to-build combos
   (``YEAR_OF_PLENTY``, ``MONOPOLY``, ``MEDICINE``, ``CRANE``, ``IRRIGATION``, ``MINING``, ``SMITH``,
   ``ENGINEER``, ``PRINTER``, ``CONSTITUTION``, ``MERCHANT``, ``MERCHANT_FLEET``, ``RESOURCE_MONOPOLY``,
   ``TRADE_MONOPOLY``).
4. Reconstructs opponent hands from public ``supply - bank - own`` counts so Monopoly cards inside the tree
   receive realistic material transfers rather than 0 from empty hands.
5. Supports ``four-islands`` and ``through-the-desert`` in addition to ``base`` and ``new-shores``.
6. Uses mode-tuned ``ExpansionBuilder`` checkpoints + C&K/Seafarers tactical policies (instead of bare
   ``DEFAULT_WEIGHTS``) for priors, macro placement scoring, and non-action phases, plus optional ``V_ck``
   MLP leaf blending in 4-player C&K.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import random

from .expansion_builder import COSTS, DEFAULT_WEIGHTS, EXPLORE_WEIGHT, ExpansionBuilder, _Context
from .expansion_mcts import (
    END, TRACKS, UnsupportedPosition, barbarian_term, clone, observe,
    public_projection, public_value, safe_menu, signature, state_digest, trade_plan, _matches, _reverses,
)
from .expansion_tactics import immediate_win
from .model import Building, BuildingKind, Commodity, Hex, Knight, KnightLevel, Resource, Route, RouteKind, Terrain, plain_copy
from .rust_backend import RustGame
from .seafarers import SeafarersGame
from .seafarers_maps import NATIVE_UNSUPPORTED_SCENARIOS, Port

MODELS = Path(__file__).with_name("models")
CK_VALUE_PATH = MODELS / "ck-value-mlp-v1.npz"

SAFE_V3_TYPES = frozenset({
    "build_city", "build_settlement", "build_route", "maritime_trade",
    "build_knight", "activate_knight", "promote_knight",
    "improve_city", "build_wall", "end_turn",
})
SAFE_DEV_CARDS = frozenset({"YEAR_OF_PLENTY", "MONOPOLY"})
SAFE_PROGRESS_CARDS = frozenset({
    "MEDICINE", "CRANE", "IRRIGATION", "MINING", "SMITH", "ENGINEER",
    "PRINTER", "CONSTITUTION", "MERCHANT", "MERCHANT_FLEET",
    "RESOURCE_MONOPOLY", "TRADE_MONOPOLY",
})
SUPPORTED_SCENARIOS_V3 = ("base", "new-shores", "four-islands", "through-the-desert")

_CACHED_CK_EVALUATOR = None


def _get_ck_evaluator():
    global _CACHED_CK_EVALUATOR
    if _CACHED_CK_EVALUATOR is False:
        return None
    if _CACHED_CK_EVALUATOR is None:
        if CK_VALUE_PATH.exists():
            try:
                from .ck_value import CKValueEvaluator
                _CACHED_CK_EVALUATOR = CKValueEvaluator.load(CK_VALUE_PATH)
            except Exception:
                _CACHED_CK_EVALUATOR = False
                return None
        else:
            return None
    return _CACHED_CK_EVALUATOR


def is_safe_v3(action: dict) -> bool:
    t = action["type"]
    if t in SAFE_V3_TYPES:
        return True
    if t == "play_development":
        return action.get("card") in SAFE_DEV_CARDS
    if t == "play_progress":
        return action.get("card") in SAFE_PROGRESS_CARDS
    return False


def check_scope_v3(obs: dict) -> None:
    v = obs["view"]
    sid = v["scenario"]["id"]
    if sid not in SUPPORTED_SCENARIOS_V3 or sid in NATIVE_UNSUPPORTED_SCENARIOS:
        raise UnsupportedPosition(f"scenario {sid!r} is outside SearchPolicyV3 scope")
    if not 3 <= len(v["players"]) <= 6:
        raise UnsupportedPosition("SearchPolicyV3 supports 3-6 players")
    if (v.get("special_build") or {}).get("rule") == "classic":
        raise UnsupportedPosition("classic special build is outside SearchPolicyV3 scope")


def public_simulator_v3(obs: dict, rng: random.Random) -> RustGame:
    """Rebuild an exact own-turn ``RustGame`` with conserved opponent hands for accurate Monopoly lookahead."""
    check_scope_v3(obs)
    v = obs["view"]
    you = v["you"]
    seat = you["id"]
    n = len(v["players"])
    ck = "cities_knights" in v["expansions"]
    if v["phase"] != "action" or v["current_player"] != seat or v["acting_players"] != [seat]:
        raise UnsupportedPosition("v3 simulator requires observer's own action phase")
    flags = v.get("turn_flags")
    if flags is None or "home_islands" not in you:
        raise UnsupportedPosition("agent_view turn flags and seat context are required")
    options = v["options"]
    g = SeafarersGame(v["scenario"]["id"], n, seed=0, cities_knights=ck,
                      domestic_trade=options["domestic_trade"], friendly_robber=options["friendly_robber"])
    g.random_desert, g.random_start = options["random_desert"], options["random_start"]
    ports = tuple(Port(row["id"], tuple(row["vertices"]), row["ratio"],
                       Resource[row["resource"].upper()] if row["resource"] else None) for row in v["layout"]["ports"])
    g.scenario = replace(g.scenario, ports=ports, layout=plain_copy(v["layout"]))
    g.layout = plain_copy(v["layout"])
    g.board.hexes = {key: Hex(key, Terrain[h["terrain"].upper()], h["number"], tuple(h["vertices"]))
                     for key, h in v["layout"]["hexes"].items()}
    order = list(v["turn_order"])
    paired = v.get("paired_turn")
    if n >= 5 and paired:
        normal, special = paired["normal_player"], paired["is_special"]
    else:
        normal, special = seat, False
    g.setup_order = order + order[::-1]
    g.setup_index = len(g.setup_order)
    g.phase = g.resume_phase = "action"
    g.turn = v["turn"]
    g.current_player = seat
    g.acting_players = [seat]
    g.normal_turn_player, g.special_turn = normal, special
    g.played_development_this_turn = flags["played_development_this_turn"]
    g.moved_ship_this_turn = flags["moved_ship_this_turn"]
    g.free_routes, g.free_route_kind = flags["free_routes"], None
    g.target_score = v["scenario"]["target_score"]
    g.last_roll = tuple(v["last_roll"]) if v.get("last_roll") else None
    g.development_deck = []
    g.progress_decks = {track: [] for track in g.progress_decks}
    g.board.buildings = {x: Building(b["owner"], BuildingKind[b["kind"]]) for x, b in v["buildings"].items()}
    g.board.routes = {x: Route(r["owner"], RouteKind[r["kind"]]) for x, r in v["routes"].items()}
    g.board.robber_hex, g.board.pirate_hex = v["robber_hex"], v["pirate_hex"]
    g.bank = {r: v["bank"][r.name] for r in Resource}
    for player, public in zip(g.players, v["players"]):
        player.played_knights = public["played_knights"]
        player.improvements = dict(public["improvements"])
        player.defender_points = public["defender_points"]
        player.progress_vp = public["progress_vp"]
        player.island_points = public["public_score_breakdown"]["New island bonus"]
    own = g.players[seat]
    own.resources = {r: you["resources"][r.name] for r in Resource}
    own.commodities = {c: you["commodities"][c.name] for c in Commodity}
    own.development = list(you["development_cards"])
    own.new_development = list(you["new_development_cards"])
    own.progress_cards = list(you["progress_cards"])
    own.island_points = you["island_points"]
    own.home_islands = set(you["home_islands"])
    own.settled_islands = set(you["settled_islands"])
    fleet = you.get("merchant_fleet")
    own.merchant_fleet = next((m for m in (*Resource, *Commodity) if m.name == fleet), None)
    g.longest_route_owner = next((p["id"] for p in v["players"] if p["has_longest_route"]), None)
    g.largest_army_owner = next((p["id"] for p in v["players"] if p["has_largest_army"]), None)
    if ck:
        g.commodity_bank = {c: v["commodity_bank"][c.name] for c in Commodity}
        g.board.knights = {x: Knight(k["owner"], KnightLevel[k["level"]], k["active"]) for x, k in v["knights"].items()}
        g.walls = set(v["walls"])
        g.metropolis_tracks = dict(v["metropolis_tracks"])
        g.merchant = deepcopy(v["merchant"])
        g.barbarian_distance = v["barbarian"]["distance"]
        g.barbarian_start_distance = v["barbarian"]["start_distance"]
        g.barbarians_have_attacked = v["barbarian"]["attacked"]
        g.last_event = v.get("event_die")

    # Deal conserved hidden materials across opponents matching public_hand_count so Monopoly lookahead works!
    others = [p for p in v["players"] if p["id"] != seat]
    res_supply = v.get("supply", {}).get("resources", g.resource_supply)
    pool = []
    for r in Resource:
        held = max(0, res_supply - g.bank[r] - own.resources[r])
        pool.extend([r] * held)
    if ck:
        com_supply = v.get("supply", {}).get("commodities", g.commodity_supply)
        for c in Commodity:
            held = max(0, com_supply - g.commodity_bank[c] - own.commodities[c])
            pool.extend([c] * held)
    total_needed = sum(p["public_hand_count"] for p in others)
    if len(pool) == total_needed and total_needed > 0:
        rng.shuffle(pool)
        offset = 0
        for p in others:
            cnt = p["public_hand_count"]
            chunk = pool[offset:offset + cnt]
            offset += cnt
            rc = Counter(x for x in chunk if isinstance(x, Resource))
            cc = Counter(x for x in chunk if isinstance(x, Commodity))
            gp = g.players[p["id"]]
            gp.resources = {r: rc[r] for r in Resource}
            if ck:
                gp.commodities = {c: cc[c] for c in Commodity}

    result = RustGame(g)
    expected, actual = public_projection(obs), public_projection(observe(result, seat))
    if expected != actual:
        raise UnsupportedPosition(f"v3 simulator mismatch: {sorted(k for k in expected if expected[k] != actual[k])}")
    return result


def safe_menu_v3(obs: dict, context: _Context, seed: int, given=frozenset(), got=frozenset()) -> list[dict]:
    """Pruned deterministic own-turn candidates including ``promote_knight`` and combo cards."""
    base_menu = safe_menu(obs, context, seed, given=given, got=got)
    seen = {signature(a) for a in base_menu}
    extras = []
    for a in obs["action_templates"]:
        t = a["type"]
        if t == "promote_knight" or (t == "play_development" and a.get("card") in SAFE_DEV_CARDS) or (
                t == "play_progress" and a.get("card") in SAFE_PROGRESS_CARDS):
            s = signature(a)
            if s not in seen and context.score(a) > -0.5:
                seen.add(s)
                extras.append(a)
    extras.sort(key=lambda a: (-context.score(a), signature(a)))
    return base_menu + extras[:4]


def _priors(scores: list[float], temperature: float = 4.0) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(max(-20.0, (s - m) / temperature)) for s in scores]
    total = sum(exps) or 1.0
    return [x / total for x in exps]


class SearchPolicyV3:
    """Own-turn PUCT search with state-digest transpositions, card combos, and upgraded Builder priors."""

    def __init__(self, seed: int = 0, *, iterations: int = 32, depth: int = 4, c_puct: float = 0.28,
                 max_macros: int = 3, max_trades: int = 4, use_ck_value: bool = True):
        self.seed = seed
        self.rng = random.Random(seed)
        self.iterations = iterations
        self.depth = depth
        self.c_puct = c_puct
        self.max_macros = max_macros
        self.max_trades = max_trades
        self.use_ck_value = use_ck_value
        self._delegates: dict[tuple[str, tuple[str, ...]], ExpansionBuilder] = {}
        self._plan = None
        self.searches = 0
        self.transposition_hits = 0

    def _delegate(self, obs: dict) -> ExpansionBuilder:
        v = obs["view"]
        key = (v["scenario"]["id"], tuple(v.get("expansions") or ()))
        delegate = self._delegates.get(key)
        if delegate is None:
            sid, exps = key
            if "cities_knights" in exps and sid != "base":
                delegate = ExpansionBuilder.load(
                    MODELS / "builder-combined.json", self.seed,
                    route_policy="marginal", explore_weight=EXPLORE_WEIGHT,
                    choice_policy="need", city_loss_policy="production",
                    progress_discard_policy="rank", hand_risk=1.0,
                    knight_policy="chase", monopoly_policy="holdings",
                )
            elif "cities_knights" in exps:
                delegate = ExpansionBuilder.load(
                    MODELS / "builder-cities_knights.json", self.seed,
                    choice_policy="need", city_loss_policy="production",
                    progress_discard_policy="rank", hand_risk=1.0,
                    knight_policy="chase", monopoly_policy="holdings",
                )
            elif "seafarers" in exps:
                delegate = ExpansionBuilder.load(
                    MODELS / "builder-seafarers.json", self.seed,
                    route_policy="marginal", explore_weight=EXPLORE_WEIGHT,
                    island_regions="scenario" if sid != "greater-catan" else "land",
                    choice_policy="need",
                )
            else:
                delegate = ExpansionBuilder(self.seed, dict(DEFAULT_WEIGHTS, port=DEFAULT_WEIGHTS["production"]),
                                            port_routes=True, choice_policy="need")
            self._delegates[key] = delegate
        return delegate

    def _make_context(self, delegate: ExpansionBuilder, obs: dict) -> _Context:
        ctx = _Context(
            obs, delegate.weights, delegate.card_policy, delegate.route_policy, delegate.token_policy,
            delegate.port_routes, delegate.gold_multiplier, delegate.explore_weight,
            threat_distance=delegate.threat_distance if delegate.defense_policy == "threat" else 0,
            newland=delegate.newland_weight, island_regions=delegate.island_regions,
        )
        ctx.need_aqueduct = delegate.choice_policy in ("need", "aqueduct")
        ctx.city_loss = delegate.city_loss_policy == "production"
        ctx.rank_discard = delegate.progress_discard_policy == "rank"
        ctx.hand_risk = delegate.hand_risk
        ctx.knight_policy = delegate.knight_policy
        ctx.monopoly_policy = delegate.monopoly_policy
        return ctx

    def _turn_trades(self, obs: dict) -> tuple[frozenset, frozenset]:
        v = obs["view"]
        seat, turn = v["you"]["id"], v.get("turn")
        given, got = set(), set()
        for e in v.get("visible_events", ()):
            a = e.get("action") or {}
            if e.get("actor") == seat and e.get("turn") == turn and a.get("type") == "maritime_trade":
                if "give" in a:
                    given.add(a["give"])
                if "get" in a:
                    got.add(a["get"])
        return frozenset(given), frozenset(got)

    def _follow_plan(self, obs: dict):
        plan = self._plan
        self._plan = None
        if not plan:
            return None
        v = obs["view"]
        if v["you"]["id"] != plan["seat"] or v["turn"] != plan["turn"]:
            return None
        expected_digest, step = plan["steps"][0]
        if state_digest(obs) != expected_digest or step not in obs["action_templates"]:
            return None
        if len(plan["steps"]) > 1:
            self._plan = {**plan, "steps": plan["steps"][1:]}
        return dict(step)

    def _commit(self, obs: dict, steps: list[dict], states: list[RustGame]) -> dict:
        v = obs["view"]
        seat = v["you"]["id"]
        digests = [state_digest(observe(s, seat)) for s in states[:-1]]
        self._plan = dict(seat=seat, turn=v["turn"], steps=list(zip(digests, steps[1:])))
        return dict(steps[0])

    def _targets(self, obs: dict, context: _Context, weights: dict) -> list[tuple[dict, dict]]:
        v = obs["view"]
        ck = "cities_knights" in v["expansions"]
        out = []
        for kind, cost, utility in context.targets:
            if kind == "SHIP" and "seafarers" not in v["expansions"]:
                continue
            if kind == "buy_development":
                match = dict(type="buy_development")
            elif kind in ("ROAD", "SHIP"):
                match = dict(type="build_route", kind=kind)
            elif kind in TRACKS:
                match = dict(type="improve_city", track=kind)
            else:
                match = dict(type=kind)
            out.append((match, cost, utility))
        if ck and barbarian_term(v) < 0:
            knights = [k for k in v["knights"].values() if k["owner"] == context.seat]
            if any(not k["active"] for k in knights):
                out.append((dict(type="activate_knight"), COSTS["activate_knight"], weights["defense"] * 2))
            elif any(k["active"] and k["level"] == "BASIC" for k in knights):
                out.append((dict(type="promote_knight"), COSTS["promote_knight"], weights["defense"] * 2))
            elif sum(k["level"] == "BASIC" for k in knights) < 2:
                out.append((dict(type="build_knight"), COSTS["build_knight"], weights["defense"] * 2))
        seen, ranked = set(), []
        for match, cost, utility in sorted(out, key=lambda t: (-t[2], signature(t[0]))):
            key = signature(match)
            if key not in seen and not any(_matches(a, match) for a in obs["action_templates"]):
                seen.add(key)
                ranked.append((match, cost))
        return ranked

    def _macros(self, obs: dict, root: RustGame, context: _Context, weights: dict, given: frozenset, got: frozenset):
        v = obs["view"]
        seat = context.seat
        rates = {a["give"]: a["ratio"] for a in obs["action_templates"] if a["type"] == "maritime_trade"}
        if not rates:
            return []
        bank = {**v["bank"], **v.get("commodity_bank", {})}
        result = []
        for match, cost in self._targets(obs, context, weights):
            if len(result) >= self.max_macros:
                break
            if match.get("type") == "buy_development":
                continue  # deck is empty in deterministic public simulator
            trades = trade_plan(context.hand, cost, rates, bank, self.max_trades, given, got)
            if not trades:
                continue
            game, steps, states = clone(root), [], []
            ok = True
            for give, get in trades:
                tmpl = next((a for a in game._legal_actions(seat)
                             if a["type"] == "maritime_trade" and a["give"] == give and a["get"] == get), None)
                if tmpl is None:
                    ok = False
                    break
                game.act(seat, tmpl)
                steps.append(tmpl)
                states.append(clone(game))
            if not ok:
                continue
            options = [a for a in game._legal_actions(seat) if _matches(a, match)]
            if not options:
                continue
            build = min(options, key=lambda a: (-context.score(a), signature(a)))
            if build["type"] == "build_route" and context.score(build) <= 0:
                continue
            game.act(seat, build)
            steps.append(build)
            states.append(game)
            result.append((steps, states))
        return result

    def choose_action(self, obs: dict) -> dict:
        winning = immediate_win(obs)
        if winning is not None:
            self._plan = None
            return winning
        delegate = self._delegate(obs)
        v = obs["view"]
        seat = v["you"]["id"]
        if v["phase"] != "action" or v["current_player"] != seat:
            return delegate.choose_action(obs)
        try:
            check_scope_v3(obs)
        except UnsupportedPosition:
            return delegate.choose_action(obs)
        planned = self._follow_plan(obs)
        if planned is not None:
            return planned
        baseline = delegate.choose_action(obs)
        if not is_safe_v3(baseline):
            return baseline
        try:
            root = public_simulator_v3(obs, self.rng)
        except UnsupportedPosition:
            return baseline
        return self._search(obs, root, baseline, delegate)

    def _leaf_value(self, game: RustGame, view_obs: dict, ctx: _Context, seat: int, weights: dict,
                    ck_eval) -> float:
        base_val = public_value(view_obs, weights, ctx)
        # Add Science L3 Aqueduct & Metropolis steal value missed by legacy expansion_mcts.public_value!
        v = view_obs["view"]
        if "cities_knights" in v["expansions"]:
            sci = v["you"]["improvements"]["SCIENCE"]
            if sci >= 3:
                base_val += 4.5  # Aqueduct unlocked (~0.45 VP worth of compounding free resources!)
            elif sci == 2:
                base_val += 1.5
        if ck_eval is not None:
            # Blend calibrated MLP win-probability (scaled so +10% win prob == +5 public_value units = 0.5 VP).
            base_val += 50.0 * ck_eval(game, seat)
        return base_val

    def _select_puct(self, node: dict) -> int:
        visits, values, priors = node["visits"], node["values"], node["priors"]
        for i, n in enumerate(visits):
            if n == 0:
                return i  # deterministic highest-prior unseen expansion first!
        sqrt_total = math.sqrt(sum(visits))
        best_i, best_score = 0, -math.inf
        for i, n in enumerate(visits):
            q = values[i] / n
            u = self.c_puct * priors[i] * sqrt_total / (1 + n)
            if q + u > best_score:
                best_score = q + u
                best_i = i
        return best_i

    def _search(self, obs: dict, root: RustGame, baseline: dict, delegate: ExpansionBuilder) -> dict:
        v = obs["view"]
        seat = v["you"]["id"]
        weights = delegate.weights
        context = self._make_context(delegate, obs)
        given, got = self._turn_trades(obs)

        ck_eval = (_get_ck_evaluator()
                   if self.use_ck_value and "cities_knights" in v["expansions"] and len(v["players"]) == 4
                   else None)

        raw_menu = safe_menu_v3(obs, context, self.seed, given=given, got=got)
        singles = sorted(raw_menu, key=lambda a: (-context.score(a), signature(a)))[:8]
        for extra in (baseline, END):
            if extra not in singles and not _reverses(extra, given, got):
                singles.append(extra)

        macros = self._macros(obs, root, context, weights, given, got) if self.max_macros else []
        for steps, path_states in macros:
            if path_states[-1].winner == seat:
                return self._commit(obs, steps, path_states)

        candidates = [(signature(a), [a]) for a in singles]
        macro_states = {}
        for steps, path_states in macros:
            mkey = "macro:" + signature(steps)
            candidates.append((mkey, steps))
            macro_states[mkey] = path_states

        if len(candidates) < 2:
            return dict(candidates[0][1][0])

        root_scores = []
        for key, steps in candidates:
            if len(steps) == 1:
                root_scores.append(context.score(steps[0]))
            else:
                root_scores.append(context.score(steps[-1]) - 0.15 * (len(steps) - 1))
        root_priors = _priors(root_scores)

        start_val = self._leaf_value(root, obs, context, seat, weights, ck_eval)
        root_digest = state_digest(obs)

        # Transposition table keyed by state_digest(obs_at_state)
        state_table: dict[str, list] = {root_digest: [root, obs, context, None]}
        node_table: dict[str, dict] = {
            root_digest: dict(
                candidates=candidates,
                priors=root_priors,
                visits=[0] * len(candidates),
                values=[0.0] * len(candidates),
                edges={},  # idx -> child_digest
            )
        }
        # Pre-seed macro terminal states into transposition table
        for idx in range(len(singles), len(candidates)):
            mkey, _ = candidates[idx]
            end_game = macro_states[mkey][-1]
            end_obs = observe(end_game, seat)
            end_dig = state_digest(end_obs)
            if end_dig not in state_table:
                state_table[end_dig] = [end_game, end_obs, None, None]
            node_table[root_digest]["edges"][idx] = end_dig

        for _ in range(self.iterations):
            cur_digest = root_digest
            trail_given, trail_got = set(given), set(got)
            path = []
            visited_in_rollout = {cur_digest}
            for depth in range(self.depth):
                s_entry = state_table[cur_digest]
                game, view_obs, ctx, _ = s_entry
                if ctx is None:
                    ctx = s_entry[2] = self._make_context(delegate, view_obs)
                node = node_table.get(cur_digest)
                if node is None:
                    menu_acts = []
                    vv = view_obs["view"]
                    if vv["phase"] == "action" and vv["current_player"] == seat and vv["acting_players"] == [seat]:
                        raw = safe_menu_v3(view_obs, ctx, self.seed,
                                           given=frozenset(trail_given), got=frozenset(trail_got))
                        # Ensure END is always ranked first or second at deeper plies so 1-visit estimates are clean!
                        ordered = sorted(raw, key=lambda a: (0 if a == END else 1, -ctx.score(a), signature(a)))[:7]
                        if END not in ordered:
                            ordered.insert(0, END)
                        menu_acts = [(signature(a), [a]) for a in ordered]
                    sc = [0.5 if steps == [END] else ctx.score(steps[0]) for _, steps in menu_acts]
                    node = node_table[cur_digest] = dict(
                        candidates=menu_acts,
                        priors=_priors(sc),
                        visits=[0] * len(menu_acts),
                        values=[0.0] * len(menu_acts),
                        edges={},
                    )
                if not node["candidates"]:
                    break
                idx = self._select_puct(node)
                path.append((node, idx))
                _, actions = node["candidates"][idx]
                if actions == [END]:
                    break
                for a in actions:
                    if a["type"] == "maritime_trade":
                        trail_given.add(a["give"])
                        trail_got.add(a["get"])
                child_digest = node["edges"].get(idx)
                if child_digest is None:
                    succ = clone(game)
                    try:
                        for a in actions:
                            succ.act(seat, a)
                    except Exception:
                        node["edges"][idx] = cur_digest
                        break
                    succ_obs = observe(succ, seat)
                    child_digest = state_digest(succ_obs)
                    node["edges"][idx] = child_digest
                    if child_digest in state_table:
                        self.transposition_hits += 1
                    else:
                        state_table[child_digest] = [succ, succ_obs, None, None]
                else:
                    self.transposition_hits += 1
                if child_digest in visited_in_rollout:
                    break
                visited_in_rollout.add(child_digest)
                cur_digest = child_digest
                if state_table[cur_digest][0].winner is not None:
                    break

            leaf_entry = state_table[cur_digest]
            if leaf_entry[3] is None:
                w = leaf_entry[0].winner
                if w is not None:
                    leaf_entry[3] = 1.0 if w == seat else -1.0
                else:
                    if leaf_entry[2] is None:
                        leaf_entry[2] = self._make_context(delegate, leaf_entry[1])
                    val = self._leaf_value(leaf_entry[0], leaf_entry[1], leaf_entry[2], seat, weights, ck_eval)
                    leaf_entry[3] = math.tanh((val - start_val) / 10.0)
            reward = leaf_entry[3]
            for node, idx in path:
                node["visits"][idx] += 1
                node["values"][idx] += reward

        self.searches += 1
        root_node = node_table[root_digest]
        # Select by robust visit count first, breaking ties by mean value!
        best_idx = max(
            range(len(candidates)),
            key=lambda i: (
                root_node["visits"][i],
                root_node["values"][i] / root_node["visits"][i] if root_node["visits"][i] else -math.inf,
                root_priors[i],
            ),
        )
        chosen_key, chosen_steps = candidates[best_idx]
        if len(chosen_steps) > 1:
            return self._commit(obs, chosen_steps, macro_states[chosen_key])
        return dict(chosen_steps[0])


def ck_mcts_v3(seed: int):
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(SearchPolicyV3(seed), seed, "ck-builder", mode="ck")


def seafarers_mcts_v3(seed: int):
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(SearchPolicyV3(seed), seed, "seafarers-builder-random", mode="seafarers")
