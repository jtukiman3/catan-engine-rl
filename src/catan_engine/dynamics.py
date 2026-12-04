"""Standardized post-simulation win/loss dynamics, capitalization, comebacks and strategy archetypes.

Reads the verified ``game_stats`` box scores and per-round snapshots already stored in
``games.jsonl.gz`` of any ``catan_engine.experiments`` run directory (or pooled list of
directories) — no extra replays required — and writes ``DYNAMICS.md`` + ``dynamics.json``.

Command line:
    PYTHONPATH=src python -m catan_engine.dynamics DIR [DIR ...]
        [--candidate P] [--reference Q] [--paired DIR_B]
        [--draws 5000] [--seed 20261006] [--out OUT_DIR]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable

from . import experiments as ex
from . import game_stats

DYNAMICS_VERSION = 1
DEFAULT_DRAWS = 5000
DEFAULT_SEED = ex.BOOTSTRAP_SEED
CHECKPOINT_ROUNDS = (5, 8, 10, 12, 15, 20)

WIN_ARCHETYPES = (
    "metropolis_rush",
    "knight_defender_control",
    "aqueduct_science_engine",
    "island_route_expansion",
    "road_race_tempo",
    "army_dev_control",
    "city_production_grinder",
)

LOSS_MODES = (
    "early_city_wipe",
    "dice_drought",
    "award_sniped_late",
    "discard_coercion_bleed",
    "stranded_track_or_hoard",
    "clean_pace_outraced",
    "outscaled_midgame",
)

OUTCOME_TIERS = (
    "disaster_loss",
    "core_loss",
    "heartbreak_loss",
    "close_win",
    "solid_win",
    "blowout_win",
)

AWARD_KEYS = (
    "longest_road",
    "largest_army",
    "metropolis_science",
    "metropolis_trade",
    "metropolis_politics",
)

AWARD_TO_VP_SOURCE = {
    "longest_road": "longest_road",
    "largest_army": "largest_army",
    "metropolis_science": "metropolises",
    "metropolis_trade": "metropolises",
    "metropolis_politics": "metropolises",
}


# ---------- small numeric helpers ----------

def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _mean(values: list[float | int]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _quantile(values: list[float | int], q: float) -> float | None:
    if not values:
        return None
    return round(game_stats._quantile(sorted(float(v) for v in values), q), 4)


def _board_draws(boards: list[str], draws: int, seed: int) -> list[Counter]:
    if len(boards) < 2 or draws <= 0:
        return []
    rng = random.Random(seed)
    return [Counter(rng.choices(boards, k=len(boards))) for _ in range(draws)]


def _ratio_bootstrap(items: list[tuple[str, float, float]], draws: list[Counter]) -> list[float] | None:
    """Board-clustered 95% CI for sum(num) / sum(den) over (board_key, num, den) pairs."""
    if not draws or not items:
        return None
    nums: dict[str, float] = defaultdict(float)
    dens: dict[str, float] = defaultdict(float)
    for b, num, den in items:
        nums[b] += num
        dens[b] += den
    samples: list[float] = []
    for drawn in draws:
        n = sum(dens[b] * k for b, k in drawn.items() if b in dens)
        samples.append(sum(nums[b] * k for b, k in drawn.items() if b in nums) / n if n else float("nan"))
    return ex._interval(samples)


def _diff_ratio_bootstrap(
    items_a: list[tuple[str, float, float]],
    items_b: list[tuple[str, float, float]],
    draws: list[Counter],
) -> list[float] | None:
    """Board-clustered 95% CI for ratio(A) - ratio(B) using shared board draws."""
    if not draws or not items_a or not items_b:
        return None
    na: dict[str, float] = defaultdict(float)
    da: dict[str, float] = defaultdict(float)
    nb: dict[str, float] = defaultdict(float)
    db: dict[str, float] = defaultdict(float)
    for b, num, den in items_a:
        na[b] += num
        da[b] += den
    for b, num, den in items_b:
        nb[b] += num
        db[b] += den
    samples: list[float] = []
    for drawn in draws:
        den_a = sum(da[b] * k for b, k in drawn.items() if b in da)
        den_b = sum(db[b] * k for b, k in drawn.items() if b in db)
        if den_a and den_b:
            va = sum(na[b] * k for b, k in drawn.items() if b in na) / den_a
            vb = sum(nb[b] * k for b, k in drawn.items() if b in nb) / den_b
            samples.append(va - vb)
        else:
            samples.append(float("nan"))
    return ex._interval(samples)


# ---------- seat extraction & classification ----------

def _classify_win_archetype(rec: dict[str, Any], cities_knights: bool) -> tuple[str, list[str]]:
    vp = rec["vp_sources"]
    tags: list[str] = []
    if vp.get("metropolises", 0) >= 4:
        tags.append("metropolis_rush")
        if vp.get("metropolises", 0) >= 8:
            tags.append("double_metropolis")
    if vp.get("defender", 0) >= 2 or (cities_knights and vp.get("defender", 0) + vp.get("largest_army", 0) >= 2):
        tags.append("knight_defender_control")
    if cities_knights and rec["science_level"] >= 3 and rec["aqueduct_cards"] >= 3:
        tags.append("aqueduct_science_engine")
    if vp.get("new_islands", 0) >= 2 or (vp.get("longest_road", 0) == 2 and rec["total_routes"] >= 10):
        tags.append("island_route_expansion")
    if vp.get("longest_road", 0) == 2:
        tags.append("road_race_tempo")
    if vp.get("largest_army", 0) + vp.get("vp_cards", 0) >= 2:
        tags.append("army_dev_control")

    for archetype in WIN_ARCHETYPES[:-1]:
        if archetype in tags:
            return archetype, tags
    tags.append("city_production_grinder")
    return "city_production_grinder", tags


def _classify_loss_modes(rec: dict[str, Any], cities_knights: bool) -> tuple[str, list[str]]:
    vp = rec["vp_sources"]
    tags: list[str] = []
    if cities_knights and rec["cities_lost"] >= 1 and (
        rec["cities_on_board"] == 0 or (rec["aqueduct_cards"] == 0 and vp.get("metropolises", 0) == 0)
    ):
        tags.append("early_city_wipe")
    if rec["luck"] is not None and rec["luck"] < 0.82:
        tags.append("dice_drought")
    awards = rec["awards"]
    sniped = False
    for key in AWARD_KEYS:
        if (awards.get(key) or {}).get("lost", 0) > 0:
            vp_key = AWARD_TO_VP_SOURCE[key]
            if vp.get(vp_key, 0) == 0:
                sniped = True
                break
    if sniped:
        tags.append("award_sniped_late")
    if rec["discarded"] >= 6 or (rec["forced_loss_share"] is not None and rec["forced_loss_share"] >= 0.22):
        tags.append("discard_coercion_bleed")
    if (
        cities_knights
        and rec["max_track_level"] == 3
        and vp.get("metropolises", 0) == 0
        and rec["margin_to_winner"] >= -3
    ) or rec["unspent_inventory"] >= 7:
        tags.append("stranded_track_or_hoard")
    if rec["margin_to_winner"] >= -2:
        tags.append("clean_pace_outraced")

    for mode in LOSS_MODES[:-1]:
        if mode in tags:
            return mode, tags
    tags.append("outscaled_midgame")
    return "outscaled_midgame", tags


def _extract_game_seats(
    row: dict[str, Any],
    spec: dict[str, Any],
    run_idx: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Extract per-seat dynamics records for one eligible completed game."""
    box = row["stats"]
    seats_box = box["seats"]
    n_players = len(seats_box)
    rules = spec["rules"]
    target_vp = rules["target_vp"]
    cities_knights = bool(rules.get("cities_knights", False))
    board_key = f"{run_idx}:{row['board_index']}"
    game_turns = row.get("turns", 0)

    # Check whether all seats carry complete round snapshots & final_state.
    has_trajectories = all("rounds" in s and "final_state" in s and s["rounds"] for s in seats_box)
    round_maps: list[dict[int, dict[str, Any]]] = []
    common_rounds: list[int] = []
    if has_trajectories:
        round_maps = [{snap["round"]: snap for snap in s["rounds"]} for s in seats_box]
        shared = set.intersection(*(set(m.keys()) for m in round_maps)) if round_maps else set()
        common_rounds = sorted(shared)
        if not common_rounds:
            has_trajectories = False

    vps = [s["outcome"]["vp"] for s in seats_box]
    records: list[dict[str, Any]] = []
    for idx, s in enumerate(seats_box):
        out = s["outcome"]
        won = bool(out["won"])
        vp = int(out["vp"])
        rivals_vp = [v for j, v in enumerate(vps) if j != idx]
        margin_to_winner = int(out["margin_to_winner"])
        margin_to_best_rival = int(out["margin_to_best_rival"])
        margin_to_field = vp - statistics.fmean(rivals_vp) if rivals_vp else 0.0
        overkill_vp = vp - target_vp

        placements = s.get("placements") or {}
        pips_by_res = placements.get("pips_by_resource") or {}
        ore_grain_pips = int(pips_by_res.get("ORE", 0)) + int(pips_by_res.get("GRAIN", 0))

        flow_totals = (s.get("flow") or {}).get("totals") or {}
        spent = int(flow_totals.get("spent", 0))
        discarded = int(flow_totals.get("discarded", 0))
        forced_loss = int(flow_totals.get("forced_loss", 0))
        transfers_received = int(flow_totals.get("transfers_received", 0))
        unspent_inventory = int(flow_totals.get("unspent_inventory", 0))
        net_theft_coercion = transfers_received - (forced_loss - discarded)

        bank_by_rate = (s.get("trading") or {}).get("bank_by_rate") or {}
        bank_3or4_trades = sum(
            int((bank_by_rate.get(rate) or {}).get("trades", 0))
            for rate in ("3:1", "4:1")
        )

        building = s.get("building") or {}
        build_counts = building.get("counts") or {}
        cards = s.get("cards") or {}
        improvements = cards.get("improvements") or {}
        imp_val = cards.get("improvement_value") or {}
        science_val = imp_val.get("SCIENCE") or {}
        trade_val = imp_val.get("TRADE") or {}

        # Trajectory metrics from common round snapshots
        checkpoints: dict[int, dict[str, Any]] = {}
        max_deficit_r5plus: int | None = None
        max_lead_r5plus: int | None = None
        income_gap_at_peak_deficit: float | None = None
        trailed_in_last_3_rounds: bool | None = None
        post_r10_vp_per_round: float | None = None
        win_trajectory: str | None = None

        if has_trajectories:
            last_r = common_rounds[-1]
            r_post = [r for r in common_rounds if r >= 5]
            post_deficits: list[tuple[int, int, float]] = []
            post_leads: list[int] = []
            last3_trailed = False

            for r in common_rounds:
                my_snap = round_maps[idx][r]
                my_vp_r = my_snap["vp"]
                rival_vps_r = [round_maps[o][r]["vp"] for o in range(n_players) if o != idx]
                max_rival_r = max(rival_vps_r) if rival_vps_r else 0
                lead_r = my_vp_r - max_rival_r
                deficit_r = max_rival_r - my_vp_r
                if r in CHECKPOINT_ROUNDS:
                    checkpoints[r] = {"lead": lead_r, "deficit": deficit_r}
                if r >= max(1, last_r - 2) and deficit_r > 0:
                    last3_trailed = True
                if r in r_post:
                    my_inc = sum(my_snap.get("income", {}).values())
                    leaders = [o for o in range(n_players) if o != idx and round_maps[o][r]["vp"] == max_rival_r]
                    leader_inc = (
                        statistics.fmean(sum(round_maps[o][r].get("income", {}).values()) for o in leaders)
                        if leaders else 0.0
                    )
                    post_deficits.append((deficit_r, r, my_inc - leader_inc))
                    post_leads.append(lead_r)

            max_deficit_r5plus = max((d for d, _, _ in post_deficits), default=0)
            max_lead_r5plus = max(post_leads, default=0)
            if max_deficit_r5plus > 0:
                for d, _r, inc_gap in post_deficits:
                    if d == max_deficit_r5plus:
                        income_gap_at_peak_deficit = inc_gap
                        break
            trailed_in_last_3_rounds = last3_trailed
            if 10 in round_maps[idx]:
                vp_r10 = round_maps[idx][10]["vp"]
                post_r10_vp_per_round = (vp - vp_r10) / max(1, (last_r + 1) - 10)
            if won:
                if trailed_in_last_3_rounds:
                    win_trajectory = "late_heist"
                elif max_deficit_r5plus <= 0:
                    win_trajectory = "wire_to_wire"
                elif max_deficit_r5plus == 1:
                    win_trajectory = "minor_dip"
                else:
                    win_trajectory = "midgame_comeback"

        rec: dict[str, Any] = {
            "run_idx": run_idx,
            "task_id": row["task_id"],
            "board_key": board_key,
            "seat": idx,
            "policy": s["label"],
            "won": won,
            "vp": vp,
            "target_vp": target_vp,
            "margin_to_winner": margin_to_winner,
            "margin_to_best_rival": margin_to_best_rival,
            "margin_to_field": margin_to_field,
            "overkill_vp": overkill_vp,
            "own_turns": int(out.get("own_turns", 0)),
            "game_turns": int(game_turns),
            "idle_turns": int(out.get("idle_turns", 0)),
            "start_pips": int(placements.get("pips", 0)),
            "ore_grain_pips": ore_grain_pips,
            "luck": (s.get("dice") or {}).get("luck"),
            "spent": spent,
            "discarded": discarded,
            "forced_loss_share": (s.get("efficiency") or {}).get("forced_loss_share"),
            "unspent_inventory": unspent_inventory,
            "bank_3or4_trades": bank_3or4_trades,
            "net_theft_coercion": net_theft_coercion,
            "vp_sources": dict(s.get("vp_sources") or {}),
            "cities_built": int(build_counts.get("city", 0)),
            "cities_on_board": int(building.get("cities_on_board", 0)),
            "total_routes": int(building.get("paid_routes", 0)) + int(building.get("free_routes", 0)),
            "awards": dict(s.get("awards") or {}),
            "cities_lost": int(cards.get("cities_lost", 0)),
            "aqueduct_cards": int(science_val.get("aqueduct_cards", 0)),
            "science_level": int(improvements.get("SCIENCE", 0)),
            "max_track_level": max((int(v) for v in improvements.values()), default=0),
            "trading_house_saved": int(trade_val.get("trading_house_saved", 0)),
            "has_trajectories": has_trajectories,
            "checkpoints": checkpoints,
            "max_deficit_r5plus": max_deficit_r5plus,
            "max_lead_r5plus": max_lead_r5plus,
            "income_gap_at_peak_deficit": income_gap_at_peak_deficit,
            "trailed_in_last_3_rounds": trailed_in_last_3_rounds,
            "post_r10_vp_per_round": post_r10_vp_per_round,
            "win_trajectory": win_trajectory,
        }
        if won:
            archetype, tags = _classify_win_archetype(rec, cities_knights)
            rec["win_archetype"] = archetype
            rec["win_tags"] = tags
            rec["loss_mode"] = None
            rec["loss_tags"] = []
        else:
            loss_mode, tags = _classify_loss_modes(rec, cities_knights)
            rec["win_archetype"] = None
            rec["win_tags"] = []
            rec["loss_mode"] = loss_mode
            rec["loss_tags"] = tags
        records.append(rec)
    return records, has_trajectories


# ---------- section builders ----------

def _infer_pair(
    specs: list[dict[str, Any]],
    policies: list[str],
    candidate: str | None,
    reference: str | None,
) -> tuple[str | None, str | None]:
    policy_set = set(policies)
    if candidate is not None and candidate not in policy_set:
        raise ValueError(f"candidate policy {candidate!r} not found in runs (available: {', '.join(policies)})")
    if reference is not None and reference not in policy_set:
        raise ValueError(f"reference policy {reference!r} not found in runs (available: {', '.join(policies)})")
    if len(policies) < 2:
        return candidate, reference
    ordered_lineup: list[str] = []
    for sp in specs:
        for p in sp.get("lineup", []):
            if p in policy_set and p not in ordered_lineup:
                ordered_lineup.append(p)
    for p in policies:
        if p not in ordered_lineup:
            ordered_lineup.append(p)
    if candidate is None:
        spec_cand = next((sp.get("candidate") for sp in specs if sp.get("candidate") in policy_set), None)
        candidate = spec_cand or ordered_lineup[0]
    if reference is None:
        reference = next((p for p in ordered_lineup if p != candidate), None)
    return candidate, reference


def _build_contrasts(
    records: list[dict[str, Any]],
    cand: str,
    ref: str,
    draws: list[Counter],
) -> dict[str, Any]:
    c_recs = [r for r in records if r["policy"] == cand]
    r_recs = [r for r in records if r["policy"] == ref]

    def contrast_metric(
        fn_a: Callable[[list[dict[str, Any]]], list[tuple[str, float, float]]],
        kind: str,
    ) -> dict[str, Any]:
        ia = fn_a(c_recs)
        ib = fn_a(r_recs)
        da = sum(d for _, _, d in ia)
        db = sum(d for _, _, d in ib)
        va = sum(n for _, n, _ in ia) / da if da else None
        vb = sum(n for _, n, _ in ib) / db if db else None
        diff = None if va is None or vb is None else round(va - vb, 4)
        ci = _diff_ratio_bootstrap(ia, ib, draws) if va is not None and vb is not None else None
        return {
            "kind": kind,
            "n_cand": int(da),
            "n_ref": int(db),
            "cand": _round(va),
            "ref": _round(vb),
            "diff": diff,
            "board_bootstrap95": ci,
        }

    specs_list: list[tuple[str, Callable[[list[dict[str, Any]]], list[tuple[str, float, float]]], str]] = [
        ("win_rate", lambda rs: [(r["board_key"], 1.0 if r["won"] else 0.0, 1.0) for r in rs], "rate"),
        ("mean_vp", lambda rs: [(r["board_key"], float(r["vp"]), 1.0) for r in rs], "value"),
        ("win_margin_in_wins", lambda rs: [(r["board_key"], float(r["margin_to_best_rival"]), 1.0) for r in rs if r["won"]], "value"),
        ("blowout_win_rate", lambda rs: [(r["board_key"], 1.0 if (r["won"] and r["margin_to_best_rival"] >= 4) else 0.0, 1.0) for r in rs], "rate"),
        ("comeback_2vp_win_rate", lambda rs: [(r["board_key"], 1.0 if r["won"] else 0.0, 1.0) for r in rs if r["has_trajectories"] and (r["max_deficit_r5plus"] or 0) >= 2], "rate"),
        ("lead_r12_conversion", lambda rs: [(r["board_key"], 1.0 if r["won"] else 0.0, 1.0) for r in rs if 12 in r["checkpoints"] and r["checkpoints"][12]["lead"] >= 0], "rate"),
        ("disaster_loss_rate", lambda rs: [(r["board_key"], 1.0 if (not r["won"] and r["margin_to_winner"] <= -6) else 0.0, 1.0) for r in rs], "rate"),
        ("close_loss_rate", lambda rs: [(r["board_key"], 1.0 if (not r["won"] and r["margin_to_winner"] >= -2) else 0.0, 1.0) for r in rs], "rate"),
        ("longest_road_vp", lambda rs: [(r["board_key"], float(r["vp_sources"].get("longest_road", 0)), 1.0) for r in rs], "value"),
        ("metropolises_vp", lambda rs: [(r["board_key"], float(r["vp_sources"].get("metropolises", 0)), 1.0) for r in rs], "value"),
        ("defender_vp", lambda rs: [(r["board_key"], float(r["vp_sources"].get("defender", 0)), 1.0) for r in rs], "value"),
        ("new_islands_vp", lambda rs: [(r["board_key"], float(r["vp_sources"].get("new_islands", 0)), 1.0) for r in rs], "value"),
        ("discarded_cards", lambda rs: [(r["board_key"], float(r["discarded"]), 1.0) for r in rs], "value"),
        ("bank_3or4_trades", lambda rs: [(r["board_key"], float(r["bank_3or4_trades"]), 1.0) for r in rs], "value"),
    ]
    return {
        "candidate": cand,
        "reference": ref,
        "metrics": {name: contrast_metric(fn, kind) for name, fn, kind in specs_list},
    }


def _build_capitalization(
    records: list[dict[str, Any]],
    policies: list[str],
    draws: list[Counter],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for pol in policies:
        rs = [r for r in records if r["policy"] == pol]
        wins = [r for r in rs if r["won"]]
        n_sg = len(rs)
        n_w = len(wins)
        margins = [r["margin_to_best_rival"] for r in wins]
        close_w = sum(m <= 1 for m in margins)
        solid_w = sum(2 <= m <= 3 for m in margins)
        blowout_w = sum(m >= 4 for m in margins)

        margin_ci = _ratio_bootstrap([(r["board_key"], float(r["margin_to_best_rival"]), 1.0) for r in wins], draws)
        post_r10_vel = [r["post_r10_vp_per_round"] for r in wins if r["post_r10_vp_per_round"] is not None]

        # Lead conversion from trajectories
        traj_rs = [r for r in rs if r["has_trajectories"]]
        checkpoints: dict[str, Any] = {}
        for rnd in CHECKPOINT_ROUNDS:
            live = [r for r in traj_rs if rnd in r["checkpoints"]]
            strict = [r for r in live if r["checkpoints"][rnd]["lead"] > 0]
            tied_or = [r for r in live if r["checkpoints"][rnd]["lead"] >= 0]
            checkpoints[str(rnd)] = {
                "live_games": len(live),
                "lead_strict": {
                    "n": len(strict),
                    "wins": sum(r["won"] for r in strict),
                    "win_rate": _round(sum(r["won"] for r in strict) / len(strict)) if strict else None,
                },
                "lead_or_tied": {
                    "n": len(tied_or),
                    "wins": sum(r["won"] for r in tied_or),
                    "win_rate": _round(sum(r["won"] for r in tied_or) / len(tied_or)) if tied_or else None,
                },
            }

        def peak_lead_block(thresh: int) -> dict[str, Any]:
            elig = [r for r in traj_rs if (r["max_lead_r5plus"] or 0) >= thresh]
            w = sum(r["won"] for r in elig)
            wr = w / len(elig) if elig else None
            return {
                "n": len(elig),
                "wins": w,
                "win_rate": _round(wr),
                "blown_rate": _round(1.0 - wr) if wr is not None else None,
            }

        result[pol] = {
            "seat_games": n_sg,
            "wins": n_w,
            "mean_win_margin": _mean(margins),
            "win_margin_board_bootstrap95": margin_ci,
            "margin_quantiles": {
                "p10": _quantile(margins, 0.10),
                "p50": _quantile(margins, 0.50),
                "p90": _quantile(margins, 0.90),
            },
            "tiers": {
                "close_1vp": {
                    "wins": close_w,
                    "share_of_wins": _round(close_w / n_w) if n_w else None,
                    "rate_per_seat_game": _round(close_w / n_sg) if n_sg else None,
                },
                "solid_2_3vp": {
                    "wins": solid_w,
                    "share_of_wins": _round(solid_w / n_w) if n_w else None,
                    "rate_per_seat_game": _round(solid_w / n_sg) if n_sg else None,
                },
                "blowout_4plus_vp": {
                    "wins": blowout_w,
                    "share_of_wins": _round(blowout_w / n_w) if n_w else None,
                    "rate_per_seat_game": _round(blowout_w / n_sg) if n_sg else None,
                },
            },
            "mean_margin_to_field": _mean([r["margin_to_field"] for r in wins]),
            "mean_overkill_vp": _mean([r["overkill_vp"] for r in wins]),
            "mean_own_turns_to_win": _mean([r["own_turns"] for r in wins]),
            "mean_game_turns_in_wins": _mean([r["game_turns"] for r in wins]),
            "mean_post_r10_vp_per_round": _mean(post_r10_vel),
            "lead_conversion_by_round": checkpoints if traj_rs else None,
            "peak_lead_retention": (
                {"ever_led_2plus": peak_lead_block(2), "ever_led_3plus": peak_lead_block(3)}
                if traj_rs else None
            ),
        }
    return result


def _build_comebacks(
    records: list[dict[str, Any]],
    policies: list[str],
    draws: list[Counter],
) -> tuple[dict[str, Any], dict[str, str]]:
    result: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    for pol in policies:
        rs = [r for r in records if r["policy"] == pol]
        traj_rs = [r for r in rs if r["has_trajectories"]]
        missing = len(rs) - len(traj_rs)
        if not traj_rs:
            result[pol] = None
            unavailable[pol] = f"{missing} seat-games have no round snapshots (legacy archive)"
            continue

        by_round: dict[str, Any] = {}
        for rnd in CHECKPOINT_ROUNDS:
            live = [r for r in traj_rs if rnd in r["checkpoints"]]
            b1 = [r for r in live if r["checkpoints"][rnd]["deficit"] == 1]
            b2 = [r for r in live if r["checkpoints"][rnd]["deficit"] == 2]
            b3 = [r for r in live if r["checkpoints"][rnd]["deficit"] >= 3]
            by_round[str(rnd)] = {
                "live_games": len(live),
                "behind_1": {"n": len(b1), "wins": sum(r["won"] for r in b1), "win_rate": _round(sum(r["won"] for r in b1) / len(b1)) if b1 else None},
                "behind_2": {"n": len(b2), "wins": sum(r["won"] for r in b2), "win_rate": _round(sum(r["won"] for r in b2) / len(b2)) if b2 else None},
                "behind_3plus": {"n": len(b3), "wins": sum(r["won"] for r in b3), "win_rate": _round(sum(r["won"] for r in b3) / len(b3)) if b3 else None},
            }

        def ever_behind(thresh: int) -> dict[str, Any]:
            elig = [r for r in traj_rs if (r["max_deficit_r5plus"] or 0) >= thresh]
            w = sum(r["won"] for r in elig)
            ci = _ratio_bootstrap([(r["board_key"], 1.0 if r["won"] else 0.0, 1.0) for r in elig], draws)
            return {
                "n": len(elig),
                "wins": w,
                "win_rate": _round(w / len(elig)) if elig else None,
                "board_bootstrap95": ci,
            }

        wins = [r for r in traj_rs if r["won"]]
        deficits_in_wins = [max(0, r["max_deficit_r5plus"] or 0) for r in wins]
        traj_counts = Counter(r["win_trajectory"] for r in wins)
        n_w = len(wins)
        win_trajectories = {
            name: {
                "wins": traj_counts[name],
                "share_of_wins": _round(traj_counts[name] / n_w) if n_w else None,
            }
            for name in ("wire_to_wire", "minor_dip", "midgame_comeback", "late_heist")
        }

        # Mechanistic Comeback Contrast: seats with max_deficit_r5plus >= 2 -> Won vs Lost
        behind2 = [r for r in traj_rs if (r["max_deficit_r5plus"] or 0) >= 2]
        cb_wins = [r for r in behind2 if r["won"]]
        cb_losses = [r for r in behind2 if not r["won"]]

        def mech_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "n": len(subset),
                "income_gap_at_peak_deficit": _mean([r["income_gap_at_peak_deficit"] for r in subset if r["income_gap_at_peak_deficit"] is not None]),
                "luck": _mean([r["luck"] for r in subset if r["luck"] is not None]),
                "cities_built": _mean([r["cities_built"] for r in subset]),
                "longest_road_vp": _mean([r["vp_sources"].get("longest_road", 0) for r in subset]),
                "metropolises_vp": _mean([r["vp_sources"].get("metropolises", 0) for r in subset]),
                "defender_vp": _mean([r["vp_sources"].get("defender", 0) for r in subset]),
                "largest_army_vp": _mean([r["vp_sources"].get("largest_army", 0) for r in subset]),
                "new_islands_vp": _mean([r["vp_sources"].get("new_islands", 0) for r in subset]),
                "aqueduct_cards": _mean([r["aqueduct_cards"] for r in subset]),
                "net_theft_coercion": _mean([r["net_theft_coercion"] for r in subset]),
                "discarded_cards": _mean([r["discarded"] for r in subset]),
            }

        result[pol] = {
            "seat_games_with_trajectories": len(traj_rs),
            "by_round": by_round,
            "ever_behind": {
                "deficit_2plus": ever_behind(2),
                "deficit_3plus": ever_behind(3),
                "deficit_4plus": ever_behind(4),
            },
            "max_deficit_overcome_in_wins": {
                "mean": _mean(deficits_in_wins),
                "p50": _quantile(deficits_in_wins, 0.50),
                "p90": _quantile(deficits_in_wins, 0.90),
                "max": max(deficits_in_wins) if deficits_in_wins else None,
            },
            "win_trajectories": win_trajectories,
            "how_comebacks_happen": {
                "comeback_wins": mech_summary(cb_wins),
                "failed_comebacks": mech_summary(cb_losses),
            },
        }
        if missing:
            unavailable[pol] = f"{missing} of {len(rs)} seat-games lacked round snapshots and were excluded"
    return result, unavailable


def _build_strategies(
    records: list[dict[str, Any]],
    policies: list[str],
) -> dict[str, Any]:
    vp_keys = list(game_stats.VP_SOURCES)
    active_vp_keys = [
        k for k in vp_keys
        if any(r["vp_sources"].get(k, 0) > 0 for r in records)
    ]

    result: dict[str, Any] = {"active_vp_sources": active_vp_keys, "policies": {}}
    for pol in policies:
        rs = [r for r in records if r["policy"] == pol]
        wins = [r for r in rs if r["won"]]
        losses = [r for r in rs if not r["won"]]
        close_losses = [r for r in losses if r["margin_to_winner"] >= -2]

        def vp_mean(subset: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "n": len(subset),
                "total_vp": _mean([r["vp"] for r in subset]),
                "sources": {k: _mean([r["vp_sources"].get(k, 0) for r in subset]) for k in vp_keys},
            }

        win_arch: dict[str, Any] = {}
        n_w = len(wins)
        win_tag_counts = Counter(tag for r in wins for tag in r["win_tags"])
        for arch in WIN_ARCHETYPES:
            sub = [r for r in wins if r["win_archetype"] == arch]
            traj_sub = [r for r in sub if r["has_trajectories"]]
            cb_n = sum((r["max_deficit_r5plus"] or 0) >= 2 for r in traj_sub)
            win_arch[arch] = {
                "wins": len(sub),
                "share_of_wins": _round(len(sub) / n_w) if n_w else None,
                "mean_win_margin": _mean([r["margin_to_best_rival"] for r in sub]),
                "mean_own_turns": _mean([r["own_turns"] for r in sub]),
                "comeback_2vp_share": _round(cb_n / len(traj_sub)) if traj_sub else None,
                "tag_rate": _round(win_tag_counts[arch] / n_w) if n_w else None,
            }

        loss_modes: dict[str, Any] = {}
        n_l = len(losses)
        loss_tag_counts = Counter(tag for r in losses for tag in r["loss_tags"])
        for mode in LOSS_MODES:
            sub = [r for r in losses if r["loss_mode"] == mode]
            loss_modes[mode] = {
                "primary_losses": len(sub),
                "primary_share": _round(len(sub) / n_l) if n_l else None,
                "prevalence_rate": _round(loss_tag_counts[mode] / n_l) if n_l else None,
                "mean_vp": _mean([r["vp"] for r in sub]),
                "mean_margin": _mean([r["margin_to_winner"] for r in sub]),
            }

        result["policies"][pol] = {
            "vp_sources_by_outcome": {
                "wins": vp_mean(wins),
                "close_losses": vp_mean(close_losses),
                "all_losses": vp_mean(losses),
            },
            "win_archetypes": win_arch,
            "loss_modes": loss_modes,
        }
    return result


def _build_tiers_and_seats(
    records: list[dict[str, Any]],
    policies: list[str],
    n_players: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tiers_out: dict[str, Any] = {}
    by_seat_out: dict[str, Any] = {}

    def tier_metrics(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(subset),
            "vp": _mean([r["vp"] for r in subset]),
            "margin": _mean([r["margin_to_best_rival"] if r["won"] else r["margin_to_winner"] for r in subset]),
            "start_pips": _mean([r["start_pips"] for r in subset]),
            "ore_grain_pips": _mean([r["ore_grain_pips"] for r in subset]),
            "luck": _mean([r["luck"] for r in subset if r["luck"] is not None]),
            "spent": _mean([r["spent"] for r in subset]),
            "discarded": _mean([r["discarded"] for r in subset]),
            "bank_3or4_trades": _mean([r["bank_3or4_trades"] for r in subset]),
            "idle_turns": _mean([r["idle_turns"] for r in subset]),
            "aqueduct_cards": _mean([r["aqueduct_cards"] for r in subset]),
            "cities_lost": _mean([r["cities_lost"] for r in subset]),
            "metro_vp": _mean([r["vp_sources"].get("metropolises", 0) for r in subset]),
            "defender_vp": _mean([r["vp_sources"].get("defender", 0) for r in subset]),
        }

    for pol in policies:
        rs = [r for r in records if r["policy"] == pol]
        losses = sorted(
            [r for r in rs if not r["won"]],
            key=lambda r: (r["margin_to_winner"], r["vp"], -r["game_turns"]),
        )
        n_l = len(losses)
        if n_l == 0:
            disaster, core, heartbreak = [], [], []
        elif n_l == 1:
            disaster, core, heartbreak = [], losses, []
        elif n_l == 2:
            disaster, core, heartbreak = losses[:1], [], losses[1:]
        else:
            k = max(1, int(n_l * 0.20))
            disaster = losses[:k]
            heartbreak = losses[n_l - k:]
            core = losses[k:n_l - k]

        wins = [r for r in rs if r["won"]]
        close_w = [r for r in wins if r["margin_to_best_rival"] <= 1]
        solid_w = [r for r in wins if 2 <= r["margin_to_best_rival"] <= 3]
        blowout_w = [r for r in wins if r["margin_to_best_rival"] >= 4]

        tiers_out[pol] = {
            "disaster_loss": tier_metrics(disaster),
            "core_loss": tier_metrics(core),
            "heartbreak_loss": tier_metrics(heartbreak),
            "close_win": tier_metrics(close_w),
            "solid_win": tier_metrics(solid_w),
            "blowout_win": tier_metrics(blowout_w),
        }

        seat_rows = []
        for s in range(n_players):
            sr = [r for r in rs if r["seat"] == s]
            sw = [r for r in sr if r["won"]]
            s_traj_b2 = [r for r in sr if r["has_trajectories"] and (r["max_deficit_r5plus"] or 0) >= 2]
            s_dis = [r for r in sr if not r["won"] and r["margin_to_winner"] <= -6]
            seat_rows.append({
                "seat": s,
                "seat_games": len(sr),
                "wins": len(sw),
                "win_rate": _round(len(sw) / len(sr)) if sr else None,
                "mean_vp": _mean([r["vp"] for r in sr]),
                "mean_win_margin": _mean([r["margin_to_best_rival"] for r in sw]),
                "comeback_2vp_rate": _round(sum(r["won"] for r in s_traj_b2) / len(s_traj_b2)) if s_traj_b2 else None,
                "disaster_loss_rate": _round(len(s_dis) / len(sr)) if sr else None,
                "start_pips": _mean([r["start_pips"] for r in sr]),
                "ore_grain_pips": _mean([r["ore_grain_pips"] for r in sr]),
            })
        by_seat_out[pol] = seat_rows
    return tiers_out, by_seat_out


def _build_paired_comparison(
    dir_a: Path,
    rows_a: list[dict[str, Any]],
    spec_a: dict[str, Any],
    dir_b: Path,
    candidate: str | None,
    draws_n: int,
    seed: int,
) -> dict[str, Any]:
    spec_b, rows_b = ex._load(dir_b)
    by_task_b = {r["task_id"]: r for r in rows_b}
    reseeded, mismatched, skipped = [], [], Counter()
    paired_games = 0
    seat_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for ra in rows_a:
        tid = ra["task_id"]
        if tid not in by_task_b:
            continue
        rb = by_task_b[tid]
        if (ra.get("seed"), ra.get("board_seed")) != (rb.get("seed"), rb.get("board_seed")):
            reseeded.append(tid)
            continue
        box_a, box_b = ra.get("stats") or {}, rb.get("stats") or {}
        if box_a.get("status") == "ok" and box_b.get("status") == "ok":
            if box_a["game"]["board"]["layout_hash"] != box_b["game"]["board"]["layout_hash"]:
                mismatched.append(tid)
                continue
        reasons = [f"{side}_{reason}" for side, reason in (("a", ex._spread_skip(ra)), ("b", ex._spread_skip(rb))) if reason]
        if reasons:
            skipped["+".join(reasons)] += 1
            continue
        paired_games += 1
        recs_a, _ = _extract_game_seats(ra, spec_a, 0)
        recs_b, _ = _extract_game_seats(rb, spec_b, 0)
        for sa, sb in zip(recs_a, recs_b):
            if candidate is None or sa["policy"] == candidate:
                seat_pairs.append((sa["board_key"], sa, sb))

    if reseeded:
        raise ex.ExperimentError(
            f"{len(reseeded)} paired tasks have different game or board seeds in the two runs: {', '.join(reseeded[:10])}"
        )
    if mismatched:
        raise ex.ExperimentError(
            f"{len(mismatched)} paired tasks have different board layouts in the two runs: {', '.join(mismatched[:10])}"
        )

    boards = sorted({b for b, _, _ in seat_pairs})
    draws = _board_draws(boards, draws_n, seed)

    def paired_delta(fn: Callable[[dict[str, Any]], float], subset: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "a_mean": None, "b_mean": None, "diff": None, "board_bootstrap95": None}
        va = [fn(sa) for _, sa, _ in subset]
        vb = [fn(sb) for _, _, sb in subset]
        diffs = [(b, fn(sa) - fn(sb), 1.0) for b, sa, sb in subset]
        return {
            "n": len(subset),
            "a_mean": _mean(va),
            "b_mean": _mean(vb),
            "diff": _round(statistics.fmean(va) - statistics.fmean(vb)),
            "board_bootstrap95": _ratio_bootstrap(diffs, draws),
        }

    both_won = [(b, sa, sb) for b, sa, sb in seat_pairs if sa["won"] and sb["won"]]
    a_won_b_lost = sum(1 for _, sa, sb in seat_pairs if sa["won"] and not sb["won"])
    a_lost_b_won = sum(1 for _, sa, sb in seat_pairs if not sa["won"] and sb["won"])
    both_lost = sum(1 for _, sa, sb in seat_pairs if not sa["won"] and not sb["won"])
    ref_policies = sorted({sb["policy"] for _, _, sb in seat_pairs})

    return {
        "a": str(dir_a),
        "b": str(dir_b),
        "candidate_a": candidate,
        "policies_b": ref_policies,
        "paired_games": paired_games,
        "paired_seat_games": len(seat_pairs),
        "skipped": dict(sorted(skipped.items())),
        "outcomes": {
            "a_won_b_lost": a_won_b_lost,
            "a_lost_b_won": a_lost_b_won,
            "both_won": len(both_won),
            "both_lost": both_lost,
        },
        "metrics": {
            "win_rate": paired_delta(lambda r: 1.0 if r["won"] else 0.0, seat_pairs),
            "vp": paired_delta(lambda r: float(r["vp"]), seat_pairs),
            "win_margin_when_both_won": paired_delta(lambda r: float(r["margin_to_best_rival"]), both_won),
            "disaster_loss_rate": paired_delta(lambda r: 1.0 if (not r["won"] and r["margin_to_winner"] <= -6) else 0.0, seat_pairs),
            "discarded_cards": paired_delta(lambda r: float(r["discarded"]), seat_pairs),
        },
    }


# ---------- main entry point ----------

def analyze_runs(
    directories: str | Path | list[str | Path],
    *,
    candidate: str | None = None,
    reference: str | None = None,
    paired: str | Path | None = None,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    out: str | Path | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Analyze one or more ``catan_engine.experiments`` directories and write DYNAMICS.md + dynamics.json."""
    started = time.perf_counter()
    dirs = [Path(directories)] if isinstance(directories, (str, Path)) else [Path(d) for d in directories]
    if not dirs:
        raise ValueError("at least one experiment directory is required")
    if paired is not None and len(dirs) != 1:
        raise ValueError("--paired requires a single primary experiment directory")

    loaded: list[tuple[Path, dict[str, Any], list[dict[str, Any]]]] = []
    specs: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    skipped = Counter()
    total_rows = 0
    eligible_games = 0
    n_players_set: set[int] = set()
    ck_flags: set[bool] = set()

    for run_idx, d in enumerate(dirs):
        spec, rows = ex._load(d)
        loaded.append((d, spec, rows))
        specs.append(spec)
        n_players_set.add(int(spec["rules"]["players"]))
        ck_flags.add(bool(spec["rules"].get("cities_knights", False)))
        total_rows += len(rows)
        for row in rows:
            reason = ex._spread_skip(row)
            if reason:
                skipped[reason] += 1
                continue
            eligible_games += 1
            recs, _ = _extract_game_seats(row, spec, run_idx)
            all_records.extend(recs)

    policies = sorted({r["policy"] for r in all_records})
    cand, ref = _infer_pair(specs, policies, candidate, reference)
    boards = sorted({r["board_key"] for r in all_records})
    boot_draws = _board_draws(boards, draws, seed)
    n_players = max(n_players_set) if n_players_set else 4
    cities_knights = any(ck_flags)

    # Overview per policy
    fair = 1.0 / n_players
    overview: dict[str, Any] = {}
    for pol in policies:
        rs = [r for r in all_records if r["policy"] == pol]
        wins = sum(r["won"] for r in rs)
        wr = wins / len(rs) if rs else None
        wr_ci = _ratio_bootstrap([(r["board_key"], 1.0 if r["won"] else 0.0, 1.0) for r in rs], boot_draws)
        overview[pol] = {
            "seat_games": len(rs),
            "wins": wins,
            "win_rate": _round(wr),
            "excess": _round(wr - fair) if wr is not None else None,
            "win_rate_board_bootstrap95": wr_ci,
            "mean_vp": _mean([r["vp"] for r in rs]),
        }

    contrasts = _build_contrasts(all_records, cand, ref, boot_draws) if cand and ref and cand != ref else None
    capitalization = _build_capitalization(all_records, policies, boot_draws)
    comebacks, traj_unavailable = _build_comebacks(all_records, policies, boot_draws)
    strategies = _build_strategies(all_records, policies)
    tiers, by_seat = _build_tiers_and_seats(all_records, policies, n_players)

    paired_comp = None
    if paired is not None:
        d0, spec0, rows0 = loaded[0]
        paired_comp = _build_paired_comparison(d0, rows0, spec0, Path(paired), cand, draws, seed)

    report: dict[str, Any] = {
        "dynamics_version": DYNAMICS_VERSION,
        "header": {
            "runs": [
                {
                    "name": sp["name"],
                    "directory": str(d.resolve()),
                    "scenario": sp["rules"]["scenario"],
                    "players": sp["rules"]["players"],
                    "cities_knights": sp["rules"]["cities_knights"],
                    "target_vp": sp["rules"]["target_vp"],
                    "domestic_trade": sp["rules"]["domestic_trade"],
                }
                for d, sp, _ in loaded
            ],
            "pooled": len(dirs) > 1,
            "cities_knights": cities_knights,
            "players": n_players,
            "candidate": cand,
            "reference": ref,
            "bootstrap": {"boards": len(boards), "draws": len(boot_draws), "seed": seed},
        },
        "integrity": {
            "total_rows": total_rows,
            "eligible_completed_games": eligible_games,
            "seat_games": len(all_records),
            "skipped": dict(sorted(skipped.items())),
        },
        "overview": overview,
        "contrasts": contrasts,
        "capitalization": capitalization,
        "comebacks": comebacks,
        "trajectories_unavailable": traj_unavailable,
        "strategies": strategies,
        "tiers": tiers,
        "by_seat": by_seat,
        "paired_comparison": paired_comp,
        "seconds": round(time.perf_counter() - started, 3),
    }

    target_dir = Path(out) if out is not None else (dirs[0] if len(dirs) == 1 else None)
    if write and target_dir is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(target_dir / "dynamics.json", report)
        _write_text_atomic(target_dir / "DYNAMICS.md", format_dynamics(report))
    return report


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ---------- Markdown formatting ----------

def _short_policy(name: str) -> str:
    return name.rsplit(":", 1)[-1] if ":" in name else name


def _fmt_pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _fmt_pp(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:+.1f}pp"


def _fmt_num(v: float | None, digits: int = 2, signed: bool = False) -> str:
    if v is None:
        return "-"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _fmt_ci(ci: list[float] | None, *, kind: str = "value", signed: bool = False) -> str:
    if ci is None:
        return "-"
    if kind == "rate":
        if signed:
            return f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]pp"
        return f"[{100 * ci[0]:.1f}%, {100 * ci[1]:.1f}%]"
    return f"[{_fmt_num(ci[0], 2, signed)}, {_fmt_num(ci[1], 2, signed)}]"


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    cell = lambda x: "-" if x is None else str(x)
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(cell(v) for v in row) + " |" for row in rows),
    ]


def format_dynamics(report: dict[str, Any]) -> str:
    h = report["header"]
    integ = report["integrity"]
    boot = h["bootstrap"]
    runs = h["runs"]
    title = runs[0]["name"] if len(runs) == 1 else f"Pooled ({', '.join(r['name'] for r in runs)})"
    scenarios = ", ".join(dict.fromkeys(r["scenario"] for r in runs))
    ck_label = " C&K" if h["cities_knights"] else ""
    skipped_txt = ", ".join(f"{k}={v}" for k, v in integ["skipped"].items()) or "none"

    lines = [
        f"# Game Dynamics Report: {title}",
        "",
        f"- Rules: {scenarios} {h['players']}p{ck_label} | eligible completed games: **{integ['eligible_completed_games']}** "
        f"(seat-games: {integ['seat_games']}, skipped: {skipped_txt})",
        f"- Bootstrap: {boot['boards']} distinct board clusters, {boot['draws']} draws, seed {boot['seed']}",
    ]
    if h["candidate"] and h["reference"]:
        lines.append(f"- Focus contrast: **{_short_policy(h['candidate'])}** vs **{_short_policy(h['reference'])}**")
    lines.append("")

    # Overview
    lines += ["## Overview", ""]
    lines += _md_table(
        ["Policy", "Seat-Games", "Wins", "Win Rate", "95% CI", "Excess", "Mean VP"],
        [
            [
                _short_policy(pol),
                ov["seat_games"],
                ov["wins"],
                _fmt_pct(ov["win_rate"]),
                _fmt_ci(ov["win_rate_board_bootstrap95"], kind="rate"),
                _fmt_pp(ov["excess"]),
                _fmt_num(ov["mean_vp"], 2),
            ]
            for pol, ov in report["overview"].items()
        ],
    )
    lines.append("")

    # Head-to-Head Contrasts
    contrasts = report.get("contrasts")
    if contrasts:
        lines += [
            f"## Head-to-Head Dynamics Contrast ({_short_policy(contrasts['candidate'])} - {_short_policy(contrasts['reference'])})",
            "",
        ]
        c_rows = []
        for name, m in contrasts["metrics"].items():
            if m["cand"] is None and m["ref"] is None:
                continue
            if name in ("metropolises_vp", "defender_vp") and not h["cities_knights"]:
                continue
            if name == "new_islands_vp" and (m["cand"] or 0) == 0 and (m["ref"] or 0) == 0:
                continue
            is_rate = m["kind"] == "rate"
            ci = m["board_bootstrap95"]
            sig = ""
            if ci is not None and (ci[0] > 0 or ci[1] < 0):
                sig = "*"
            c_rows.append([
                name,
                _fmt_pct(m["cand"]) if is_rate else _fmt_num(m["cand"], 2),
                _fmt_pct(m["ref"]) if is_rate else _fmt_num(m["ref"], 2),
                (_fmt_pp(m["diff"]) if is_rate else _fmt_num(m["diff"], 2, True)) + sig,
                _fmt_ci(ci, kind=m["kind"], signed=True),
            ])
        lines += _md_table(["Metric", _short_policy(contrasts["candidate"]), _short_policy(contrasts["reference"]), "Diff", "95% CI"], c_rows)
        lines += ["", "`*` indicates board-clustered 95% CI excludes 0.", ""]

    # Pillar 1: Capitalization
    lines += ["## 1. Capitalization & Closing Power (When Winning or Ahead)", ""]
    cap_rows = []
    for pol, c in report["capitalization"].items():
        q = c["margin_quantiles"]
        t = c["tiers"]
        cap_rows.append([
            _short_policy(pol),
            c["wins"],
            _fmt_num(c["mean_win_margin"], 2),
            _fmt_ci(c["win_margin_board_bootstrap95"]),
            f"{_fmt_num(q['p10'], 1)} / {_fmt_num(q['p50'], 1)} / {_fmt_num(q['p90'], 1)}",
            _fmt_pct(t["close_1vp"]["share_of_wins"]),
            _fmt_pct(t["solid_2_3vp"]["share_of_wins"]),
            f"{_fmt_pct(t['blowout_4plus_vp']['share_of_wins'])} ({_fmt_pct(t['blowout_4plus_vp']['rate_per_seat_game'])} all)",
            _fmt_num(c["mean_overkill_vp"], 2),
            _fmt_num(c["mean_own_turns_to_win"], 1),
            _fmt_num(c["mean_post_r10_vp_per_round"], 2),
        ])
    lines += _md_table(
        ["Policy", "Wins", "Mean Margin", "95% CI", "P10/P50/P90", "+1 Close", "+2..3 Solid", "+4+ Blowout", "Overkill VP", "Own Turns", "Post-R10 VP/Rnd"],
        cap_rows,
    )
    lines.append("")

    # Lead conversion table
    has_lead = any(c["lead_conversion_by_round"] is not None for c in report["capitalization"].values())
    if has_lead:
        lines += ["### Lead Conversion & Blown Leads", ""]
        lead_rows = []
        for pol, c in report["capitalization"].items():
            lc = c["lead_conversion_by_round"]
            pr = c["peak_lead_retention"]
            if not lc or not pr:
                continue
            lead_rows.append([
                _short_policy(pol),
                f"{_fmt_pct(lc['8']['lead_or_tied']['win_rate'])} (n={lc['8']['lead_or_tied']['n']})",
                f"{_fmt_pct(lc['12']['lead_or_tied']['win_rate'])} (n={lc['12']['lead_or_tied']['n']})",
                f"{_fmt_pct(lc['15']['lead_or_tied']['win_rate'])} (n={lc['15']['lead_or_tied']['n']})",
                f"{_fmt_pct(pr['ever_led_2plus']['win_rate'])} / blown {_fmt_pct(pr['ever_led_2plus']['blown_rate'])} (n={pr['ever_led_2plus']['n']})",
                f"{_fmt_pct(pr['ever_led_3plus']['win_rate'])} / blown {_fmt_pct(pr['ever_led_3plus']['blown_rate'])} (n={pr['ever_led_3plus']['n']})",
            ])
        lines += _md_table(
            ["Policy", "Lead/Tie R8 -> Win", "Lead/Tie R12 -> Win", "Lead/Tie R15 -> Win", "Ever +2 VP Lead (Conv / Blown)", "Ever +3 VP Lead (Conv / Blown)"],
            lead_rows,
        )
        lines.append("")

    # Pillar 2: Comebacks
    lines += ["## 2. Comeback Mechanics (When Behind, How Does It Come Back?)", ""]
    if report["trajectories_unavailable"]:
        for pol, reason in report["trajectories_unavailable"].items():
            lines.append(f"- {_short_policy(pol)}: {reason}")
        lines.append("")

    valid_cb = {pol: cb for pol, cb in report["comebacks"].items() if cb is not None}
    if valid_cb:
        cb_rows = []
        for pol, cb in valid_cb.items():
            eb = cb["ever_behind"]
            md = cb["max_deficit_overcome_in_wins"]
            wt = cb["win_trajectories"]
            cb_rows.append([
                _short_policy(pol),
                f"{_fmt_pct(eb['deficit_2plus']['win_rate'])} {_fmt_ci(eb['deficit_2plus']['board_bootstrap95'], kind='rate')} (n={eb['deficit_2plus']['n']})",
                f"{_fmt_pct(eb['deficit_3plus']['win_rate'])} (n={eb['deficit_3plus']['n']})",
                f"{_fmt_pct(eb['deficit_4plus']['win_rate'])} (n={eb['deficit_4plus']['n']})",
                f"{_fmt_num(md['mean'], 2)} (max {md['max']})",
                _fmt_pct(wt["wire_to_wire"]["share_of_wins"]),
                _fmt_pct(wt["minor_dip"]["share_of_wins"]),
                _fmt_pct(wt["midgame_comeback"]["share_of_wins"]),
                _fmt_pct(wt["late_heist"]["share_of_wins"]),
            ])
        lines += _md_table(
            ["Policy", "Trailed >=2 VP -> Win", "Trailed >=3 VP -> Win", "Trailed >=4 VP -> Win", "Deficit Overcome (Wins)", "Wire-to-Wire", "Minor Dip", "Midgame CB", "Late Heist"],
            cb_rows,
        )
        lines.append("")

        lines += ["### Conditional Win Rate When Behind at Live Round Checkpoints", ""]
        chk_rows = []
        for pol, cb in valid_cb.items():
            for rnd in ("8", "12", "15"):
                b = cb["by_round"][rnd]
                chk_rows.append([
                    _short_policy(pol),
                    f"R{rnd}",
                    b["live_games"],
                    f"{_fmt_pct(b['behind_1']['win_rate'])} (n={b['behind_1']['n']})",
                    f"{_fmt_pct(b['behind_2']['win_rate'])} (n={b['behind_2']['n']})",
                    f"{_fmt_pct(b['behind_3plus']['win_rate'])} (n={b['behind_3plus']['n']})",
                ])
        lines += _md_table(["Policy", "Round", "Live Games", "Behind 1 VP -> Win", "Behind 2 VP -> Win", "Behind 3+ VP -> Win"], chk_rows)
        lines.append("")

        lines += ["### How Comebacks Happen (Trailed >=2 VP at R>=5: Comeback Wins vs Failed Comebacks)", ""]
        mech_headers = ["Policy", "Group", "N", "Income Gap @ Peak Deficit", "Luck", "Cities", "Road VP", "Metro VP", "Def VP", "Islands VP", "Aqueduct", "Net Theft/Coerc", "Discards"]
        mech_rows = []
        for pol, cb in valid_cb.items():
            hc = cb["how_comebacks_happen"]
            for grp_label, grp in (("Comeback Wins", hc["comeback_wins"]), ("Failed Comebacks", hc["failed_comebacks"])):
                mech_rows.append([
                    _short_policy(pol),
                    grp_label,
                    grp["n"],
                    _fmt_num(grp["income_gap_at_peak_deficit"], 3, True),
                    _fmt_num(grp["luck"], 3),
                    _fmt_num(grp["cities_built"], 2),
                    _fmt_num(grp["longest_road_vp"], 2),
                    _fmt_num(grp["metropolises_vp"], 2),
                    _fmt_num(grp["defender_vp"], 2),
                    _fmt_num(grp["new_islands_vp"], 2),
                    _fmt_num(grp["aqueduct_cards"], 2),
                    _fmt_num(grp["net_theft_coercion"], 2, True),
                    _fmt_num(grp["discarded_cards"], 2),
                ])
        lines += _md_table(mech_headers, mech_rows)
        lines.append("")

    # Pillar 3: Strategies & Loss Modes
    lines += ["## 3. Strategy Taxonomy: How It Wins vs How It Loses", ""]
    active_vp = report["strategies"]["active_vp_sources"]
    vp_rows = []
    for pol, st in report["strategies"]["policies"].items():
        for label, key in (("Wins", "wins"), ("Close Losses (-1..-2)", "close_losses"), ("All Losses", "all_losses")):
            blk = st["vp_sources_by_outcome"][key]
            vp_rows.append([
                _short_policy(pol),
                label,
                blk["n"],
                _fmt_num(blk["total_vp"], 2),
                *(_fmt_num(blk["sources"].get(k), 2) for k in active_vp),
            ])
    lines += _md_table(["Policy", "Outcome", "N", "Total VP", *active_vp], vp_rows)
    lines.append("")

    lines += ["### Primary Win Archetypes", ""]
    arch_rows = []
    for pol, st in report["strategies"]["policies"].items():
        for arch in WIN_ARCHETYPES:
            a = st["win_archetypes"][arch]
            if a["wins"] == 0:
                continue
            arch_rows.append([
                _short_policy(pol),
                arch,
                a["wins"],
                _fmt_pct(a["share_of_wins"]),
                _fmt_num(a["mean_win_margin"], 2),
                _fmt_num(a["mean_own_turns"], 1),
                _fmt_pct(a["comeback_2vp_share"]),
            ])
    lines += _md_table(["Policy", "Win Archetype", "Wins", "Share of Wins", "Mean Margin", "Own Turns", "Comeback Share"], arch_rows)
    lines.append("")

    lines += ["### Loss & Failure-Mode Diagnostics", ""]
    lm_rows = []
    for pol, st in report["strategies"]["policies"].items():
        for mode in LOSS_MODES:
            m = st["loss_modes"][mode]
            if m["primary_losses"] == 0 and (m["prevalence_rate"] or 0) == 0:
                continue
            lm_rows.append([
                _short_policy(pol),
                mode,
                m["primary_losses"],
                _fmt_pct(m["primary_share"]),
                _fmt_pct(m["prevalence_rate"]),
                _fmt_num(m["mean_vp"], 2),
                _fmt_num(m["mean_margin"], 2, True),
            ])
    lines += _md_table(["Policy", "Loss Mode", "Primary N", "Primary Share", "Any-Tag Prevalence", "Mean VP", "Mean Margin"], lm_rows)
    lines.append("")

    # Pillar 4: Outcome Tiers & Seat Curve
    lines += ["## 4. Outcome Percentile Tiers & Seat Curve", ""]
    tier_rows = []
    for pol, tmap in report["tiers"].items():
        for tier_name in OUTCOME_TIERS:
            t = tmap[tier_name]
            if t["n"] == 0:
                continue
            tier_rows.append([
                _short_policy(pol),
                tier_name,
                t["n"],
                _fmt_num(t["vp"], 2),
                _fmt_num(t["margin"], 2, True),
                _fmt_num(t["start_pips"], 1),
                _fmt_num(t["ore_grain_pips"], 1),
                _fmt_num(t["luck"], 3),
                _fmt_num(t["discarded"], 2),
                _fmt_num(t["bank_3or4_trades"], 2),
                _fmt_num(t["aqueduct_cards"], 2) if h["cities_knights"] else "-",
                _fmt_num(t["cities_lost"], 2) if h["cities_knights"] else "-",
            ])
    lines += _md_table(
        ["Policy", "Tier", "N", "VP", "Margin", "Start Pips", "Ore+Grain", "Luck", "Discards", "3:1/4:1 Bank", "Aqueduct", "Cities Lost"],
        tier_rows,
    )
    lines.append("")

    lines += ["### Seat / Pick-Order Curve", ""]
    seat_rows = []
    for pol, s_list in report["by_seat"].items():
        for s in s_list:
            seat_rows.append([
                _short_policy(pol),
                f"Seat {s['seat']}",
                s["seat_games"],
                _fmt_pct(s["win_rate"]),
                _fmt_num(s["mean_vp"], 2),
                _fmt_num(s["mean_win_margin"], 2),
                _fmt_pct(s["comeback_2vp_rate"]),
                _fmt_pct(s["disaster_loss_rate"]),
                _fmt_num(s["start_pips"], 1),
                _fmt_num(s["ore_grain_pips"], 1),
            ])
    lines += _md_table(
        ["Policy", "Seat", "N", "Win Rate", "Mean VP", "Win Margin", "2+VP CB Rate", "Disaster Rate", "Start Pips", "Ore+Grain"],
        seat_rows,
    )
    lines.append("")

    paired = report.get("paired_comparison")
    if paired:
        o = paired["outcomes"]
        lines += [
            "## 5. Paired Same-Seat Cross-Run Comparison (A vs B)",
            "",
            f"- Run A: `{paired['a']}` | Run B: `{paired['b']}`",
            f"- Paired games: {paired['paired_games']} | paired seat-games: {paired['paired_seat_games']} | "
            f"A won / B lost: **{o['a_won_b_lost']}**, A lost / B won: **{o['a_lost_b_won']}**, "
            f"both won: {o['both_won']}, both lost: {o['both_lost']}",
            "",
        ]
        p_rows = []
        for name, m in paired["metrics"].items():
            is_rate = name.endswith("rate")
            p_rows.append([
                name,
                m["n"],
                _fmt_pct(m["a_mean"]) if is_rate else _fmt_num(m["a_mean"], 2),
                _fmt_pct(m["b_mean"]) if is_rate else _fmt_num(m["b_mean"], 2),
                _fmt_pp(m["diff"]) if is_rate else _fmt_num(m["diff"], 2, True),
                _fmt_ci(m["board_bootstrap95"], kind="rate" if is_rate else "value", signed=True),
            ])
        lines += _md_table(["Metric", "Pairs", "A Mean", "B Mean", "A - B", "95% CI"], p_rows)
        lines.append("")

    return "\n".join(lines)


# ---------- CLI ----------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m catan_engine.dynamics",
        description="Post-simulation win/loss capitalization, comebacks and strategy archetypes.",
    )
    parser.add_argument("directories", type=Path, nargs="+", help="one or more experiments run directories")
    parser.add_argument("--candidate", help="focus candidate policy name")
    parser.add_argument("--reference", help="focus reference policy name")
    parser.add_argument("--paired", type=Path, help="paired second run directory on the same boards/seeds")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS, help="board bootstrap draws (default 5000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="bootstrap RNG seed")
    parser.add_argument("--out", type=Path, help="output directory for DYNAMICS.md + dynamics.json")
    args = parser.parse_args(argv)
    if args.draws < 0:
        parser.error("--draws must be non-negative")
    try:
        should_write = args.out is not None or len(args.directories) == 1
        report = analyze_runs(
            args.directories,
            candidate=args.candidate,
            reference=args.reference,
            paired=args.paired,
            draws=args.draws,
            seed=args.seed,
            out=args.out,
            write=should_write,
        )
        print(format_dynamics(report), end="")
        return 0
    except ValueError as error:
        parser.error(str(error))
    except ex.ExperimentError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
