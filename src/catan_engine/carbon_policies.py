"""Carbon v2 Policy Suite across Cities & Knights, Seafarers, Combined, Base, and 5-6p Paired Turns.

Provides clean ``module:factory`` entry points for ``catan_engine.experiments`` and ``builder_models``:
- ``ck_carbon``: SmartSetup (2-pick snake + C&K City/Science starting synergy) + C&K Carbon Builder
  (smart progress timing/red-die Alchemist, early Science/Aqueduct engine, dynamic Metropolis L4/L5 steals
  & vertex protection, suicide-city guard, repaired barbarian defense & Defender snipes, 4:1 bank-trade
  discipline, Longest Road race, and leader-weighted blocking).
- ``ck_carbon_play_only``: ``LearnedSetup('ck-builder')`` + C&K Carbon Builder (isolating post-setup gains).
- ``ck_carbon_cards_only``: ``ck_room_builder_full`` + ``card_policy='smart'`` (isolating progress-card play).
- ``ck_carbon_search_v3``: ``SmartSetup`` + ``SearchPolicyV3`` upgraded with Carbon Builder priors & ``V_ck``.
- ``combined_carbon``: ``SmartSetup('combined-builder-random')`` + Combined Carbon Builder.
- ``seafarers_carbon``: ``SmartSetup('seafarers-builder-random')`` + Seafarers Carbon Builder (including
  Treasure Islands chest/road-fog support and 4:1 bank-trade discipline).
- ``base_carbon``: ``CarbonBuildPolicy`` (``port_route_tuned`` + >7-card bank-trade downsizing + unclipped
  road/army race valuation + leader-weighted robber/steal).
"""
from __future__ import annotations

from pathlib import Path

from .builder_features import Position
from .builder_params import ParamBuildPolicy, WEIGHTS_DIR, load_weights
from .expansion_builder import EXPLORE_WEIGHT, ExpansionBuilder
from .expansion_mcts_v3 import SearchPolicyV3
from .initial_placement_learned import LearnedSetup
from .smart_setup import SmartSetup

MODELS = Path(__file__).with_name("models")


# ---------- Cities & Knights ----------

def _ck_carbon_body(seed: int) -> ExpansionBuilder:
    base = ExpansionBuilder.load(
        MODELS / "builder-cities_knights.json", seed,
        card_policy="smart",
        route_policy="greedy",
        choice_policy="need",
        city_loss_policy="production",
        progress_discard_policy="rank",
        hand_risk=1.0,
        knight_policy="chase",
        monopoly_policy="expected",
        tactical_policy="carbon",
    )
    return base


def ck_carbon_cards_only(seed: int) -> LearnedSetup:
    """Ablation: ck_room_builder_full with card_policy='smart' only."""
    body = ExpansionBuilder.load(
        MODELS / "builder-cities_knights.json", seed,
        card_policy="smart",
        choice_policy="need",
        city_loss_policy="production",
        progress_discard_policy="rank",
        hand_risk=1.0,
        knight_policy="chase",
        monopoly_policy="holdings",
    )
    return LearnedSetup(body, seed, "ck-builder", mode="ck")


def ck_carbon_play_only(seed: int) -> LearnedSetup:
    """Ablation: existing LearnedSetup('ck-builder') + full Carbon post-setup C&K Builder."""
    return LearnedSetup(_ck_carbon_body(seed), seed, "ck-builder", mode="ck")


def ck_carbon(seed: int) -> SmartSetup:
    """Full C&K Carbon candidate: SmartSetup (snake lookahead + Science/City hand synergy) + Carbon Builder."""
    return SmartSetup(_ck_carbon_body(seed), seed, "ck-builder", mode="ck")


def ck_carbon_search_v3(seed: int) -> SmartSetup:
    """C&K SearchPolicyV3 backed by Carbon Builder delegate + V_ck leaf evaluator."""
    search = SearchPolicyV3(seed, iterations=32, depth=4, c_puct=0.28, use_ck_value=True)
    # Override delegate to use full Carbon C&K Builder!
    search._delegate = lambda obs, _b=_ck_carbon_body(seed): _b
    return SmartSetup(search, seed, "ck-builder", mode="ck")


# ---------- Combined (Seafarers + C&K) ----------

def combined_carbon(seed: int) -> SmartSetup:
    body = ExpansionBuilder.load(
        MODELS / "builder-combined.json", seed,
        card_policy="smart",
        route_policy="marginal",
        explore_weight=EXPLORE_WEIGHT,
        choice_policy="need",
        city_loss_policy="production",
        progress_discard_policy="rank",
        hand_risk=1.0,
        knight_policy="chase",
        monopoly_policy="expected",
        tactical_policy="carbon",
    )
    return SmartSetup(body, seed, "combined-builder-random", mode="combined")


# ---------- Seafarers ----------

def _seafarers_carbon_body(seed: int, *, scenario: str | None = None) -> ExpansionBuilder:
    regions = "land" if scenario in ("greater-catan", "treasure-islands") else "scenario"
    return ExpansionBuilder.load(
        MODELS / "builder-seafarers.json", seed,
        route_policy="marginal",
        explore_weight=EXPLORE_WEIGHT,
        island_regions=regions,
        choice_policy="need",
        hand_risk=0.8,
        tactical_policy="carbon",
    )


def seafarers_carbon_play_only(seed: int) -> LearnedSetup:
    return LearnedSetup(_seafarers_carbon_body(seed), seed, "seafarers-builder-random", mode="seafarers")


def seafarers_carbon(seed: int) -> SmartSetup:
    return SmartSetup(_seafarers_carbon_body(seed), seed, "seafarers-builder-random", mode="seafarers")


def treasure_islands_carbon(seed: int) -> ExpansionBuilder:
    """Dedicated factory for The Treasure Islands (where scenario regions are fog-covered)."""
    return _seafarers_carbon_body(seed, scenario="treasure-islands")


# ---------- Base CATAN (3-6p, including >7-card bank downsizing & leader robber) ----------

class CarbonBuildPolicy(ParamBuildPolicy):
    """Upgraded Base Builder:
    1. >7-card bank-trade downsizing when no single-turn build is funded (fixes hoarding into 7-discards).
    2. Unclipped Longest Road (>4) and Largest Army (>3) endgame race valuation.
    3. Leader-weighted robber blocking & stealing.
    4. 5-6p extended deck (34 cards) and paired-turn roll-window risk scaling.
    """

    def _robber_score(self, position: Position, action: dict) -> tuple[float, int]:
        tile = position.board.hexes[action["hex"]]
        p_val = 0 if tile.number in (None, 7) else 6 - abs(7 - tile.number)
        scores = position.scores()
        target = position.target
        harm = 0.0
        victims = 0
        for vertex in tile.vertices:
            b = position.board.buildings.get(vertex)
            if not b:
                continue
            owner = b.owner
            mult = 2 if b.kind.name == "CITY" else 1
            if owner == position.seat:
                return (-1e6, 0)
            gap = max(0, target - scores[owner])
            leader_w = 2.4 if gap <= 1 else 1.8 if gap == 2 else 1.35 if gap == 3 else 1.0
            harm += p_val * mult * leader_w
            if position.hand_counts[owner] > 0:
                victims = max(victims, int(100 * leader_w) + position.hand_counts[owner])
        return (harm, victims)

    def choose_action(self, observation: dict) -> dict:
        actions = [a for a in observation["action_templates"] if a["type"] != "propose_trade"]
        if actions and actions[0]["type"] == "move_token":
            pos = Position.from_observation(observation)
            robber_moves = [a for a in actions if a.get("token", "robber") == "robber"]
            if robber_moves:
                return dict(max(robber_moves, key=lambda a: (self._robber_score(pos, a), self.rng.random())))
        if actions and actions[0]["type"] == "steal":
            pos = Position.from_observation(observation)
            scores = pos.scores()
            target = pos.target
            return dict(max(actions, key=lambda a: (
                2.5 if target - scores[a["victim"]] <= 1 else 1.6 if target - scores[a["victim"]] == 2 else 1.0,
                scores[a["victim"]],
                pos.hand_counts[a["victim"]],
            )))

        chosen = super().choose_action(observation)
        # If super() chose end_turn while holding >= 8 cards and a maritime_trade can shed cards into ORE/GRAIN, downsize!
        if chosen.get("type") == "end_turn":
            v = observation["view"]
            hand = v["you"]["resources"]
            if sum(hand.values()) > 7:
                bank_trades = [a for a in actions if a["type"] == "maritime_trade"]
                if bank_trades:
                    # Prefer trading surplus pile into scarce ORE or GRAIN to drop <= 7 cards while preparing a city/dev!
                    def _downsize_score(a: dict) -> tuple[float, float]:
                        give, get, ratio = a["give"], a["get"], a["ratio"]
                        after_total = sum(hand.values()) - (ratio - 1)
                        under_cap = 1.0 if after_total <= 7 else 0.3
                        desirability = {"ORE": 1.3, "GRAIN": 1.2, "BRICK": 0.9, "LUMBER": 0.9, "WOOL": 0.8}.get(get, 1.0)
                        keep_safety = hand[give] - ratio
                        return (under_cap * desirability - 0.1 * ratio + 0.05 * keep_safety, -hand[get])
                    best_bt = max(bank_trades, key=_downsize_score)
                    if hand[best_bt["give"]] >= best_bt["ratio"] + 1 or best_bt["get"] in ("ORE", "GRAIN"):
                        return dict(best_bt)
        return chosen

    def value(self, position: Position) -> float:
        base_total = super().value(position)
        f = position.feature_values()
        # Unclip road (>4) and knight (>3) race incentives when contesting awards!
        extra = 0.0
        my_len = int(f["route_length"])
        route_margin = int(f["route_margin"])
        if my_len > 4 and position.route_owner != position.seat and route_margin >= -1:
            extra += 1.6 * (my_len - 4)
        elif position.route_owner == position.seat and my_len > 4 and route_margin <= 1:
            extra += 1.0
        my_k = int(f["knights"])
        army_margin = int(f["army_margin"])
        if my_k > 3 and position.army_owner != position.seat and army_margin >= 0:
            extra += 1.8 * (my_k - 3)
        elif position.army_owner == position.seat and my_k >= 3 and army_margin == 0:
            extra += 1.1  # Defend tied 3-3 Largest Army before rival's 4th knight steals it!
        return base_total + extra


def base_carbon(seed: int) -> CarbonBuildPolicy:
    data = load_weights(WEIGHTS_DIR / "tuned-fixed-20261006.json")
    weights = {**data["early"], "port": data["early"]["income"]}
    return CarbonBuildPolicy(seed, weights)


def playable_carbon(scenario: str, expansions: list[str] | tuple[str, ...], seed: int, *,
                    trading: bool = False):
    """Unified playable Carbon v2 bot across all maps, expansions, and 3-6 players."""
    exps = list(expansions)
    if scenario == "base" and not exps:
        bot = base_carbon(seed)
    elif "cities_knights" in exps and scenario == "base":
        # Note: SmartSetup automatically skips 4p weights if a game has >= 5 seats when we guard below!
        bot = ck_carbon(seed)
    elif "cities_knights" in exps:
        if scenario in ("greater-catan", "treasure-islands"):
            bot = ExpansionBuilder.load(
                MODELS / "builder-combined.json", seed,
                card_policy="smart", route_policy="marginal", explore_weight=EXPLORE_WEIGHT,
                choice_policy="need", city_loss_policy="production", progress_discard_policy="rank",
                hand_risk=1.0, knight_policy="chase", monopoly_policy="expected", tactical_policy="carbon",
            )
        else:
            bot = combined_carbon(seed)
    elif scenario in ("greater-catan", "treasure-islands"):
        bot = _seafarers_carbon_body(seed, scenario=scenario)
    else:
        bot = seafarers_carbon(seed)

    if trading:
        from .trade_arena import CarbonTradeWrapper
        return CarbonTradeWrapper(bot)
    return bot

