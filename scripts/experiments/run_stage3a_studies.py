"""Stage 3A Empirical Studies:
1. Two-Round Synthetic Human-Archetype Trader Arena (Base + C&K, trade_review=True):
   - Exploitability vs ExtortionistHuman ("The Shark")
   - Counter-Offer Value Capture vs CounterHagglerHuman ("The Haggler", including open requests!)
   - C&K Domestic Resource+Commodity Trading vs Non-Trading ck_carbon
2. 5-6p Paired-Turn Spend/Hoard + Bank-Trade Dynamics Study:
   - Tests the hypothesis that paired extra spend turns strongly reward controlled hoarding + bank/harbor
     conversion (cutting 7-discards and accelerating cities) even when domestic_trade=False!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from catan_engine import headless
from catan_engine.carbon_policies import base_carbon, ck_carbon, _ck_carbon_body
from catan_engine.expansion_builder import ExpansionBuilder, MODELS
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.smart_setup import SmartSetup
from catan_engine.trade_arena import CarbonTradeWrapper, CounterHagglerHuman, ExtortionistHuman
from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator


def _obs_with_counters(game: SeafarersGame, pid: int) -> dict[str, Any]:
    """Allow bots/humans in the Two-Round Arena to use counter_trade templates cleanly."""
    v = game.view(pid)
    # Temporarily compute legal actions with is_bot=False so counter_trade template is visible!
    was_bot = game.players[pid].is_bot
    game.players[pid].is_bot = False
    actions = game._legal_actions(pid)
    game.players[pid].is_bot = was_bot
    return {"actor": pid, "view": v, "action_templates": actions}


def _play_two_round_arena_game(args: tuple[str, int, int]) -> dict[str, Any]:
    mode, b_idx, rot = args
    seed = 9200001000 + b_idx * 13 + rot
    ck = (mode == "ck_trader_vs_nontrader")
    game = SeafarersGame("base", 4, seed=seed, board_seed=9200000000 + b_idx,
                         cities_knights=ck, domestic_trade=True)
    game.trade_review = True

    if mode == "shark_exploitability":
        # 1 Extortionist Shark + 1 CarbonTrader + 1 LegacyTTB + 1 Non-Trader
        raw = [
            ("shark", ExtortionistHuman(base_carbon(seed + 1), seed=seed + 1)),
            ("carbon_trader", CarbonTradeWrapper(base_carbon(seed + 2))),
            ("legacy_ttb", TradeWrapper(base_carbon(seed + 3), TurnsToBuildNegotiator())),
            ("non_trader", base_carbon(seed + 4)),
        ]
    elif mode == "haggler_counter_arena":
        # 2 CounterHagglers (only trade via counter-offers & open requests!) + 1 CarbonTrader + 1 LegacyTTB
        raw = [
            ("carbon_trader", CarbonTradeWrapper(base_carbon(seed + 1))),
            ("haggler", CounterHagglerHuman(base_carbon(seed + 2), seed=seed + 2)),
            ("legacy_ttb", TradeWrapper(base_carbon(seed + 3), TurnsToBuildNegotiator())),
            ("haggler", CounterHagglerHuman(base_carbon(seed + 4), seed=seed + 4)),
        ]
    else:  # ck_trader_vs_nontrader (2 CarbonTrader C&K vs 2 Non-Trading ck_carbon)
        raw = [
            ("ck_carbon_trader", CarbonTradeWrapper(ck_carbon(seed + 1))),
            ("ck_carbon_notrade", ck_carbon(seed + 2)),
            ("ck_carbon_trader", CarbonTradeWrapper(ck_carbon(seed + 3))),
            ("ck_carbon_notrade", ck_carbon(seed + 4)),
        ]

    rotated = raw[rot:] + raw[:rot]
    names = [n for n, _ in rotated]
    bots = [p for _, p in rotated]

    trades_by = Counter()
    counters_confirmed = Counter()
    extortions = 0
    steps = 0
    while game.winner is None and steps < 3800:
        actor = min(game.acting_players)
        obs = _obs_with_counters(game, actor) if names[actor] in ("shark", "haggler", "carbon_trader", "ck_carbon_trader") else bot_observation(game, actor)
        obs["step"] = steps
        act = bots[actor].choose_action(obs)
        if act["type"] == "confirm_trade":
            partner = act["player"]
            resp = (game.pending_trade.get("responses") or {}).get(partner, {})
            trades_by[names[actor]] += 1
            trades_by[names[partner]] += 1
            if resp.get("status") == "countered":
                counters_confirmed[names[actor]] += 1
            if names[actor] == "shark" or names[partner] == "shark":
                # Check if shark got >=2 net cards
                give, rec = game._trade_terms(partner)
                if (names[actor] == "shark" and sum(rec.values()) > sum(give.values())) or (
                        names[partner] == "shark" and sum(give.values()) > sum(rec.values())):
                    extortions += 1
        game.act(actor, act)
        steps += 1

    return {
        "board": b_idx,
        "completed": game.winner is not None,
        "seats": names,
        "winner_policy": names[game.winner] if game.winner is not None else None,
        "trades_by": dict(trades_by),
        "counters_confirmed": dict(counters_confirmed),
        "extortions": extortions,
    }


def _play_paired_study_game(args: tuple[int, int, int]) -> dict[str, Any]:
    """Compare Paired-Aware Hoard+Bank Builder vs Eager-Spend (6-roll fear / un-gated 4:1) at 6p paired vs 4p!"""
    players, b_idx, rot = args
    board_seed = 9300000000 + players * 1000 + b_idx
    game_seed = board_seed * 19 + rot
    env = headless.make_env("base", players, cities_knights=True, domestic_trade=False,
                            turn_rule="paired", backend="rust", board_seed=board_seed, max_steps=5000)
    obs = env.reset(seed=game_seed)

    # Arm A: Paired-window hoard + bank-disciplined Carbon C&K Builder
    # Arm B: Eager-spend (treats 6p as 6-roll discard risk + eager mid-turn 4:1 trades)
    def make_hoard_bank(s: int):
        b = _ck_carbon_body(s)
        return SmartSetup(b, s, "ck-builder", mode="ck") if players == 4 else b

    def make_eager_spend(s: int):
        b = ExpansionBuilder.load(
            MODELS / "builder-cities_knights.json", s,
            card_policy="smart",
            choice_policy="need",
            city_loss_policy="production",
            progress_discard_policy="rank",
            hand_risk=1.8,  # Over-fears 7-discards across 6 seats -> dumps hand eagerly instead of saving for cities!
            knight_policy="chase",
            monopoly_policy="expected",
            tactical_policy="legacy",  # Un-gated 4:1 trades + 6-roll expected_discard horizon!
        )
        return SmartSetup(b, s, "ck-builder", mode="ck") if players == 4 else b

    lineup = (["hoard_bank", "eager_spend"] * (players // 2))
    rotated = lineup[rot:] + lineup[:rot]
    bots = [(make_hoard_bank if name == "hoard_bank" else make_eager_spend)(game_seed * 17 + i)
            for i, name in enumerate(rotated)]

    discards = Counter()
    cities_built = Counter()
    paired_bank_trades = Counter()
    while env.actor is not None and not env.truncated:
        actor = env.actor
        v = obs["view"]
        act = bots[actor].choose_action(obs)
        p_name = rotated[actor]
        if act["type"] == "discard":
            discards[p_name] += act["count"]
        elif act["type"] == "build_city" or (act["type"] == "play_progress" and act.get("card") == "MEDICINE"):
            cities_built[p_name] += 1
        elif act["type"] == "maritime_trade" and (v.get("paired_turn") or {}).get("is_special"):
            paired_bank_trades[p_name] += 1
        obs = env.step(actor, act)["observation"]

    w = env.game.winner
    return {
        "players": players,
        "board": b_idx,
        "completed": w is not None and not env.truncated,
        "seats": rotated,
        "winner_policy": rotated[w] if w is not None else None,
        "discards": dict(discards),
        "cities_built": dict(cities_built),
        "paired_bank_trades": dict(paired_bank_trades),
    }


def main() -> None:
    t0 = time.perf_counter()
    arena_results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for mode, n_boards in (
            ("shark_exploitability", 40),
            ("haggler_counter_arena", 50),
            ("ck_trader_vs_nontrader", 50),
        ):
            tasks = [(mode, b, r) for b in range(n_boards) for r in range(4)]
            rows = [r for r in pool.map(_play_two_round_arena_game, tasks, chunksize=4) if r["completed"]]
            policies = sorted({s for r in rows for s in r["seats"]})
            rates = {}
            trades = {}
            counters = {}
            for p in policies:
                sg = sum(r["seats"].count(p) for r in rows)
                wins = sum(r["winner_policy"] == p for r in rows)
                rates[p] = round(wins / sg, 4) if sg else 0.0
                trades[p] = round(sum(r["trades_by"].get(p, 0) for r in rows) / max(1, sg), 2)
                counters[p] = round(sum(r["counters_confirmed"].get(p, 0) for r in rows) / max(1, sg), 2)
            arena_results[mode] = {
                "games": len(rows),
                "win_rates": rates,
                "trades_per_seat_game": trades,
                "counters_confirmed_per_seat_game": counters,
                "shark_extortions_succeeded": sum(r["extortions"] for r in rows),
            }
            print(f"[Arena {mode}]", json.dumps(arena_results[mode]))

        paired_results = {}
        for players, n_boards in ((4, 50), (6, 40)):
            tasks = [(players, b, r) for b in range(n_boards) for r in range(players)]
            rows = [r for r in pool.map(_play_paired_study_game, tasks, chunksize=4) if r["completed"]]
            sg_h = sum(r["seats"].count("hoard_bank") for r in rows)
            sg_e = sum(r["seats"].count("eager_spend") for r in rows)
            w_h = sum(r["winner_policy"] == "hoard_bank" for r in rows)
            w_e = sum(r["winner_policy"] == "eager_spend" for r in rows)
            paired_results[f"{players}p"] = {
                "games": len(rows),
                "fair_share": round(1.0 / players, 4),
                "hoard_bank_win_rate": round(w_h / sg_h, 4),
                "eager_spend_win_rate": round(w_e / sg_e, 4),
                "hoard_minus_eager_pp": round(100 * (w_h / sg_h - w_e / sg_e), 2),
                "discards_per_seat": {
                    "hoard_bank": round(sum(r["discards"].get("hoard_bank", 0) for r in rows) / sg_h, 2),
                    "eager_spend": round(sum(r["discards"].get("eager_spend", 0) for r in rows) / sg_e, 2),
                },
                "cities_built_per_seat": {
                    "hoard_bank": round(sum(r["cities_built"].get("hoard_bank", 0) for r in rows) / sg_h, 2),
                    "eager_spend": round(sum(r["cities_built"].get("eager_spend", 0) for r in rows) / sg_e, 2),
                },
                "paired_turn_bank_trades_per_seat": {
                    "hoard_bank": round(sum(r["paired_bank_trades"].get("hoard_bank", 0) for r in rows) / sg_h, 2),
                    "eager_spend": round(sum(r["paired_bank_trades"].get("eager_spend", 0) for r in rows) / sg_e, 2),
                },
            }
            print(f"[Paired {players}p]", json.dumps(paired_results[f"{players}p"]))

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "two_round_trade_arena": arena_results,
        "paired_turn_hoard_bank_study": paired_results,
    }
    Path("work/carbon_stage3a_studies.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
