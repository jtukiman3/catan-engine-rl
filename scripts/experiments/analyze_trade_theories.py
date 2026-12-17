"""Paired game-dynamics analysis for the trade-theories experiment (docs/benchmarks/trade-theories-2026-12-02.md).

Usage:
  python scripts/analyze_trade_theories.py OUT_ROOT [--stages r1 b a c d] [--maps base ns fi]
                                           [--replay] [--workers 2] [--json out.json]
  python scripts/analyze_trade_theories.py OUT_ROOT --prefix trade-bank-p5

OUT_ROOT holds one experiment directory per spec (trade-theories-<stage>-<map>-<arm>[...]) and the controls
trade-theories-ctl-<map>. Every candidate game is paired with the control game on the same board and dice; a seat
is compared with the same seat in that control game. Roles per candidate game: candidate seat(s), trade partners
(seats that completed >= 1 trade with a candidate in that game) and non-partners. Board-clustered bootstrap 95% CIs
(10000 draws, seed 20261202), boards of all requested maps pooled as clusters.

Box-score metrics (always): pace (game turn reaching 5/7/9/target VP, censored at game length, with the reached
share; VP after rounds 5/10/15, final VP carried forward), build tempo (paid builds per 10 own turns), efficiency
(bank/port cards given, cards lost to 7-discards and to steals, idle own turns share), player trades, offers made
and accepted, win rate (secondary) and game shape (turns, final VP spread = leader minus mean of the others,
max opponent VP at rounds 10/15 = leader pace; with no non-candidate seat, as in the -4c specs, each candidate's
max over the other seats, averaged over the candidates).
Acceptance rate: offers accepted / offers made by the candidate; in stage d (human proxy) it is the candidate's own
responses (responses_accepted / (accepted + rejected)), i.e. how often it accepted the naive human's offers, and the
offer-based ratio is reported as candidate.offer_acceptance_rate.
Partially finished runs: spec directories without games.jsonl.gz (still running, missing) or unreadable are skipped
and listed under "skipped" in the report (and on stderr); games whose control or replay is missing are excluded.
--replay adds per-trade metrics by re-playing candidate and control games: at each completed trade, both sides'
TTB scalar ETB gain (min + 0.5 x second-best, from each side's own observation; "turns saved"), the TTB-predicted
rolls to the next build vs the realised rolls to the next paid build, and both sides' realised VP gain over the
next 12 game turns.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import random
import sys

THEORY = "catan_engine.trade_theories:"
P5_THEORY = "catan_engine.trade_bank_live:"
NAIVE = "catan_engine.trade_theories:naive_human"
VP_LEVELS = (5, 7, 9)
ROUNDS = (5, 10, 15)
BUILD_KEYS = ("road", "ship", "settlement", "city", "development")
BUILD_ACTIONS = ("build_settlement", "build_city", "build_route", "buy_development")
HORIZON = 12  # game turns for the realised VP gain after a trade


# ----------------------------------------------------------------------------- loading

def load(directory: Path):
    """Finished rows of a spec directory, or None if it has none yet (missing / still running / unreadable)."""
    path = directory / "games.jsonl.gz"
    if not path.exists() or (directory / "games.partial.jsonl").exists():   # a resumed run keeps both
        return None
    try:
        with gzip.open(path, "rt") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, EOFError, ValueError):
        return None


def skip_reason(directory: Path) -> str:
    if not directory.exists():
        return "missing"
    if not (directory / "games.jsonl.gz").exists():
        return "unfinished (no games.jsonl.gz)"
    if (directory / "games.partial.jsonl").exists():
        return "unfinished (resumed, games.partial.jsonl present)"
    if not (directory / "spec.json").exists():
        return "no spec.json"
    return "unreadable"


def load_lineup(directory: Path):
    try:
        return json.loads((directory / "spec.json").read_text())["lineup"]
    except (OSError, ValueError, KeyError):
        return None


def complete(row) -> bool:
    return (row is not None and not row["truncated"] and not row["error"] and row["winner"] is not None
            and isinstance(row.get("stats"), dict) and row["stats"].get("status") == "ok")


def candidate_seats(row, lineup, prefix="trade-theories") -> list[int]:
    """Seats holding the stage's candidate policy: theory policies other than the naive human; in stage d the
    candidate is lineup[1] (which may be the plain TTB trader)."""
    if lineup[0] == NAIVE:
        return [s for s, p in enumerate(row["seats"]) if p == lineup[1]]
    if prefix == "trade-bank-p5":
        return [s for s, p in enumerate(row["seats"]) if p.startswith(P5_THEORY)]
    return [s for s, p in enumerate(row["seats"]) if p.startswith(THEORY) and p != NAIVE]


# ----------------------------------------------------------------------------- per-seat metrics

def seat_metrics(row, seat: int) -> dict[str, float]:
    stats = row["stats"]
    s = stats["seats"][seat]
    target = stats["game"]["target_score"]
    turns = row["turns"]
    out = {"won": float(row["winner"] == seat), "vp": s["outcome"]["vp"]}
    levels = s["outcome"]["vp_level_turn"]
    for k in VP_LEVELS + (target,):
        name = "target" if k == target else str(k)
        reached = levels.get(str(k))
        out[f"turn_to_{name}"] = reached if reached is not None else turns   # censored at game length
        out[f"reached_{name}"] = float(reached is not None)
    rounds = {r["round"]: r for r in s["rounds"]}
    for k in ROUNDS:
        out[f"vp_r{k}"] = rounds[k]["vp"] if k in rounds else s["outcome"]["vp"]
    own = max(1, s["outcome"]["own_turns"])
    counts = s["building"]["counts"]
    out["builds_per_10_turns"] = 10 * sum(counts.get(k, 0) for k in BUILD_KEYS) / own
    out["bank_cards_given"] = s["trading"]["bank_cards_given"]
    out["discarded"] = sum(s["transfers"]["forced_discards"].values())
    out["stolen"] = sum(v.get("suffered", 0) for v in s["transfers"]["random_theft"].values())
    out["idle_share"] = s["outcome"]["idle_turns"] / own
    player = s["trading"]["player"]
    out["offers_made"] = player["offers_made"]
    out["offers_accepted"] = player["offers_accepted"]
    out["responses_accepted"] = player.get("responses_accepted", 0)
    out["responses_rejected"] = player.get("responses_rejected", 0)
    out["player_trades"] = len(s["trading"]["detail"]["player_trades"])
    out["player_cards_given"] = s["trading"]["player_cards_given"]
    out["player_cards_received"] = s["trading"]["player_cards_received"]
    return out


def game_metrics(row) -> dict[str, float]:
    seats = row["stats"]["seats"]
    vps = [s["outcome"]["vp"] for s in seats]
    leader = max(vps)
    others = sorted(vps)[:-1]
    return {"turns": row["turns"], "trades": row["actions"].get("accept_trade", 0),
            "proposals": row["actions"].get("propose_trade", 0),
            "vp_spread": leader - sum(others) / len(others)}


def partners_of(row, seats: list[int]) -> set[int]:
    out = set()
    for seat in seats:
        for trade in row["stats"]["seats"][seat]["trading"]["detail"]["player_trades"]:
            out.add(trade["partner"])
    return out - set(seats)


def max_opponent(row, seats: list[int], key: str) -> float:
    """Leader pace seen by the candidate seats: max over the non-candidate seats. When every seat is a candidate
    (-4c), each candidate's max over the other seats, averaged over the candidates."""
    values = [seat_metrics(row, o)[key] for o in range(len(row["seats"]))]
    others = [v for o, v in enumerate(values) if o not in seats]
    if others:
        return max(others)
    return sum(max(v for o, v in enumerate(values) if o != s) for s in seats) / len(seats)


def acceptance_cells(metrics: dict, stage_d: bool) -> dict[str, tuple[float, float]]:
    """(numerator, denominator) per acceptance metric for one candidate seat. Stage d asks how often the candidate
    accepted the naive human's offers, so its acceptance rate uses the candidate's responses."""
    offers = (metrics["offers_accepted"], metrics["offers_made"])
    if not stage_d:
        return {"acceptance_rate": offers}
    responses = metrics["responses_accepted"] + metrics["responses_rejected"]
    return {"acceptance_rate": (metrics["responses_accepted"], responses), "offer_acceptance_rate": offers}


def settle_latency(open_watch: list, player: int, kind: str, pre_phase: str, rolls: int) -> None:
    """Close the trade-to-build watches of ``player`` on a paid build. Routes built outside the action phase
    (Road Building, gold/diplomat free routes) are free and do not count."""
    if kind not in BUILD_ACTIONS or (kind == "build_route" and pre_phase != "action"):
        return
    for item in list(open_watch):
        entry, side, seat, start = item
        if seat == player and f"{side}_real_rolls" not in entry:
            entry[f"{side}_real_rolls"] = rolls - start
            open_watch.remove(item)


# ----------------------------------------------------------------------------- replay metrics

def _replay_trades(args):
    """Per completed trade in one game: both parties' TTB scalar gain, predicted vs realised rolls to the next
    paid build, and realised VP gain over HORIZON game turns."""
    replay_path, = args
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from catan_engine.headless import env_from_replay
    from catan_engine.trader import TurnsToBuildNegotiator, _apply
    from catan_engine.trade_theories import scalar
    with gzip.open(replay_path, "rt") as handle:
        record = json.load(handle)
    env = env_from_replay(record, 0)
    seafarers = record["scenario"] != "base"
    trades, open_watch, pending = [], [], None
    rolls = 0

    def score(seat, hand=None):
        negotiator = TurnsToBuildNegotiator(seafarers=seafarers)
        observation = env.observe(seat)
        negotiator.observe(observation)
        context = negotiator.context(observation)
        own = dict(observation["view"]["you"]["resources"]) if hand is None else hand
        return context.score(own)

    for decision in record["decisions"]:
        player, action = decision["player"], decision["action"]
        kind = action["type"]
        if kind == "propose_trade":
            pending = (player, action)
        if kind == "accept_trade" and pending is not None:
            proposer, offer = pending
            entry = {"step": env.steps, "turn": env.game.turn, "proposer": proposer, "responder": player,
                     "cards_proposer_gives": sum(offer["give"].values()),
                     "cards_proposer_gets": sum(offer["receive"].values())}
            for side, seat, give, get in (("proposer", proposer, offer["give"], offer["receive"]),
                                          ("responder", player, offer["receive"], offer["give"])):
                hand = dict(env.observe(seat)["view"]["you"]["resources"])
                before = score(seat, hand)
                after = score(seat, _apply(hand, give, get))
                entry[f"{side}_gain"] = scalar(before) - scalar(after)
                entry[f"{side}_pred_rolls"] = after[0]
                entry[f"{side}_vp0"] = env.game._score(seat, reveal_vp=True)
            trades.append(entry)
            for side in ("proposer", "responder"):
                open_watch.append((entry, side, entry[side], rolls))
        pre_phase = env.game.phase
        env.step(player, action)
        if kind == "roll":
            rolls += 1
        settle_latency(open_watch, player, kind, pre_phase, rolls)
        for entry in trades:
            if "proposer_vp_h" not in entry and (env.game.turn >= entry["turn"] + HORIZON or env.game.winner is not None):
                for side in ("proposer", "responder"):
                    entry[f"{side}_vp_h"] = env.game._score(entry[side], reveal_vp=True) - entry[f"{side}_vp0"]
    for entry in trades:
        if "proposer_vp_h" not in entry:
            for side in ("proposer", "responder"):
                entry[f"{side}_vp_h"] = env.game._score(entry[side], reveal_vp=True) - entry[f"{side}_vp0"]
    return str(replay_path), trades


_REPLAYS: dict[str, list] = {}   # replay path -> trades, shared by the per-map and pooled passes


def replay_all(paths, workers):
    missing = [p for p in paths if p not in _REPLAYS]
    if missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            _REPLAYS.update(pool.map(_replay_trades, [(p,) for p in missing], chunksize=4))
    return {p: _REPLAYS[p] for p in paths}


def trade_rows(trades, seats: set[int]):
    """Per trade where one party is in ``seats``: (mine, partner) dicts of gain / predicted / realised / VP gain."""
    out = []
    for t in trades:
        for me_side, other_side in (("proposer", "responder"), ("responder", "proposer")):
            if t[me_side] in seats and t[other_side] not in seats:
                mine = {k[len(me_side) + 1:]: v for k, v in t.items() if k.startswith(me_side + "_")}
                theirs = {k[len(other_side) + 1:]: v for k, v in t.items() if k.startswith(other_side + "_")}
                mine["role"] = me_side
                mine["partner_seat"] = t[other_side]
                out.append((mine, theirs))
    return out


# ----------------------------------------------------------------------------- statistics

def bootstrap(cells, draws=10000, seed=20261202):
    """cells: per board (sum, count). Mean of sum/count with a board-clustered 95% interval."""
    cells = [c for c in cells if c[1]]
    if not cells:
        return None
    rng = random.Random(seed)
    n = len(cells)
    estimate = sum(a for a, _ in cells) / sum(b for _, b in cells)
    values = []
    for _ in range(draws):
        sample = [cells[rng.randrange(n)] for _ in range(n)]
        values.append(sum(a for a, _ in sample) / sum(b for _, b in sample))
    values.sort()
    return [round(estimate, 4), round(values[int(0.025 * draws)], 4), round(values[int(0.975 * draws) - 1], 4)]


class Acc:
    """Per metric, per (map, board) cluster: running (sum, count)."""

    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))

    def add(self, metric, cluster, value, weight=1):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        cell = self.data[metric][cluster]
        cell[0] += value
        cell[1] += weight

    def report(self):
        out = {}
        for metric, cells in sorted(self.data.items()):
            b = bootstrap(list(cells.values()))
            out[metric] = {"mean": b[0] if b else None, "ci": b[1:] if b else None,
                           "n": sum(c[1] for c in cells.values())}
        return out


# ----------------------------------------------------------------------------- analysis

def analyze_arm(root: Path, stage: str, arm: str, maps, replay: bool, workers: int,
                prefix: str = "trade-theories"):
    acc = Acc()
    info = {"games": 0, "incomplete_pairs_excluded": 0, "skipped": {}}
    pending_replays = []
    pairs = []
    for short in maps:
        directory = root / f"{prefix}-{stage}-{short}-{arm}"
        rows = load(directory)
        lineup = load_lineup(directory) if rows is not None else None
        if rows is None or lineup is None:
            info["skipped"][directory.name] = skip_reason(directory)
            continue
        stage_d = lineup[0] == NAIVE
        ctl_dir = root / f"{prefix}-ctl-{short}"
        ctl_rows = None if stage_d else load(ctl_dir)
        if not stage_d and ctl_rows is None:
            info["skipped"][directory.name] = f"control {ctl_dir.name} {skip_reason(ctl_dir)}"
            continue
        ctl = {(r["board_index"], r["dice_index"]): r for r in ctl_rows or []}
        for row in rows:
            control = ctl.get((row["board_index"], row["dice_index"]))
            if not complete(row) or (not stage_d and not complete(control)):
                info["incomplete_pairs_excluded"] += 1
                continue
            files = [directory / row["replay_file"]] if replay else []
            if replay and control is not None:
                files.append(ctl_dir / control["replay_file"])
            if not all(f.exists() for f in files):
                info["incomplete_pairs_excluded"] += 1
                continue
            info["games"] += 1
            pairs.append((short, directory, row, control, lineup))
            pending_replays.extend(files)
    replays = replay_all(sorted(set(map(str, pending_replays))), workers) if replay else {}
    for short, directory, row, control, lineup in pairs:
        cluster = (short, row["board_index"])
        cands = candidate_seats(row, lineup, prefix)
        partners = partners_of(row, cands)
        roles = {"candidate": cands, "partner": sorted(partners),
                 "nonpartner": [s for s in range(len(row["seats"])) if s not in cands and s not in partners]}
        if lineup[0] == NAIVE:
            roles["naive"] = [s for s, p in enumerate(row["seats"]) if p == NAIVE]
        for role, seats in roles.items():
            for seat in seats:
                metrics = seat_metrics(row, seat)
                base = seat_metrics(control, seat) if control is not None else None
                for key, value in metrics.items():
                    acc.add(f"{role}.{key}", cluster, value)
                    if base is not None:
                        acc.add(f"{role}.{key}.change", cluster, value - base[key])
        if prefix == "trade-bank-p5" and stage == "sp":
            for seat in cands:
                for key, value in seat_metrics(row, seat).items():
                    acc.add(f"seat{seat}.{key}", cluster, value)
        game = game_metrics(row)
        base_game = game_metrics(control) if control is not None else None
        for key, value in game.items():
            acc.add(f"game.{key}", cluster, value)
            if base_game:
                acc.add(f"game.{key}.change", cluster, value - base_game[key])
        if control is not None:
            for key in ("vp_r10", "vp_r15", "vp"):
                acc.add(f"leader.max_opponent_{key}.change", cluster,
                        max_opponent(row, cands, key) - max_opponent(control, cands, key))
        # candidate acceptance (pooled ratio) and, outside stage d, the same seats in control
        for seat in cands:
            for name, (num, den) in acceptance_cells(seat_metrics(row, seat), lineup[0] == NAIVE).items():
                acc.add(f"candidate.{name}", cluster, num, den)
            if control is not None:
                for name, (num, den) in acceptance_cells(seat_metrics(control, seat), False).items():
                    acc.add(f"control_same_seat.{name}", cluster, num, den)
        if replay:
            for label, game_row, game_dir in (("cand", row, directory),
                                              ("ctl", control, root / f"{prefix}-ctl-{short}")):
                if game_row is None:
                    continue
                trades = replays[str(game_dir / game_row["replay_file"])]
                for mine, theirs in trade_rows(trades, set(cands)):
                    acc.add(f"trade.{label}.my_gain", cluster, mine["gain"])
                    acc.add(f"trade.{label}.partner_gain", cluster, theirs["gain"])
                    acc.add(f"trade.{label}.gain_margin", cluster, mine["gain"] - theirs["gain"])
                    acc.add(f"trade.{label}.my_vp_h", cluster, mine["vp_h"])
                    acc.add(f"trade.{label}.partner_vp_h", cluster, theirs["vp_h"])
                    for who, d in (("my", mine), ("partner", theirs)):
                        if "real_rolls" in d:
                            acc.add(f"trade.{label}.{who}_latency_minus_predicted", cluster,
                                    d["real_rolls"] - d["pred_rolls"])
                            acc.add(f"trade.{label}.{who}_latency", cluster, d["real_rolls"])
                # per game totals: partner turns saved by trading with these seats, paired below
                partner_total = sum(t["gain"] for _, t in trade_rows(trades, set(cands)))
                acc.add(f"trade.{label}.partner_gain_per_game", cluster, partner_total)
            cand_total = sum(t["gain"] for _, t in trade_rows(replays[str(directory / row["replay_file"])], set(cands)))
            if control is not None:
                ctl_total = sum(t["gain"] for _, t in trade_rows(
                    replays[str(root / f"{prefix}-ctl-{short}" / control["replay_file"])], set(cands)))
                acc.add("trade.partner_gain_per_game.change", cluster, cand_total - ctl_total)
    return {**info, "metrics": acc.report()}


def verdict(stage_arm: str, metrics: dict) -> dict:
    """Pre-registered per-theory rules (docs/benchmarks/trade-theories-2026-12-02.md)."""
    def ci(name):
        return (metrics.get(name) or {}).get("ci")
    pace = ci("candidate.vp_r15.change")
    out = {"own_pace_vp_r15_change": pace,
           "pace_holds": bool(pace and pace[0] > -0.25), "pace_improves": bool(pace and pace[0] > 0)}
    arm = stage_arm.split("/")[-1]
    if "t1" in arm:
        partner = ci("trade.partner_gain_per_game.change")
        out["T1_partner_gain_falls"] = bool(partner and partner[1] < 0)
        out["T1_pass"] = out["T1_partner_gain_falls"] and out["pace_holds"]
    if "t2" in arm:
        trades = ci("candidate.player_trades.change")
        accepted = ci("candidate.offers_accepted.change")
        out["T2_trades_rise"] = bool(trades and trades[0] > 0)
        out["T2_accepted_offers_rise"] = bool(accepted and accepted[0] > 0)
        out["T2_pass"] = out["T2_trades_rise"] and out["T2_accepted_offers_rise"] and out["pace_improves"]
    if "t3" in arm:
        leader = ci("leader.max_opponent_vp_r15.change")
        out["T3_leader_slowed"] = bool(leader and leader[1] < 0)
        out["T3_pass"] = out["T3_leader_slowed"]
    if "t4" in arm:
        out["T4_pass"] = out["pace_improves"]
    win = ci("candidate.won.change")
    out["win_rate_change"] = win
    out["helps_by_win_rate"] = bool(win and win[0] > 0)
    return out


def p5_verdict(metrics: dict) -> dict:
    """Phase 5 pooled primary verdict and the pre-registered secondary readouts."""
    pace = metrics.get("candidate.vp_r15.change") or {}
    mean, ci = pace.get("mean"), pace.get("ci")
    if mean is None or not ci:
        result = "FAIL"
    elif ci[0] > 0:
        result = "IMPROVES"
    elif mean >= 0 and ci[0] >= -0.05:
        result = "PASS"
    else:
        result = "FAIL"
    def metric(name):
        item = metrics.get(name) or {}
        return {"mean": item.get("mean"), "ci": item.get("ci")}
    return {"primary": result, "own_vp_r15_change": metric("candidate.vp_r15.change"),
            "win_rate_change": metric("candidate.won.change"),
            "trades_per_game": metric("game.trades"),
            "per_trade_candidate_gain": metric("trade.cand.my_gain"),
            "per_trade_partner_gain": metric("trade.cand.partner_gain"),
            "partner_vp_r15_change": metric("partner.vp_r15.change"),
            "nonpartner_vp_r15_change": metric("nonpartner.vp_r15.change"),
            "strongest_opponent_vp_r15_change": metric("leader.max_opponent_vp_r15.change")}


def arms_in(root: Path, stage: str, maps, prefix="trade-theories") -> list[str]:
    arms = set()
    for short in maps:
        stem = f"{prefix}-{stage}-{short}-"
        arms |= {d.name[len(stem):] for d in root.glob(stem + "*") if (d / "games.jsonl.gz").exists()}
    return sorted(arms)


def expected_skips(specs: Path, root: Path, stages, maps, prefix="trade-theories") -> dict[str, str]:
    """Pre-registered spec names (from the specs directory) whose results are not readable under ``root``."""
    out = {}
    for spec in sorted(specs.glob(f"{prefix}-*.json")):
        name = spec.stem
        parts = name[len(prefix) + 1:].split("-")
        if len(parts) < 2 or parts[1] not in maps or (parts[0] != "ctl" and parts[0] not in stages):
            continue
        if load(root / name) is None:
            out[name] = skip_reason(root / name)
    return out


def p5_text(report: dict) -> str:
    lines = ["Trade-bank Phase 5 analysis", ""]
    for key, item in report.items():
        if key == "skipped":
            continue
        if key.startswith("r/"):
            lines.append(f"{key}: {json.dumps(item['verdict'], sort_keys=True)}")
        else:
            metrics = item["pooled"]["metrics"]
            summary = {f"seat{seat}_vp_r15": (metrics.get(f"seat{seat}.vp_r15") or {}).get("mean")
                       for seat in range(4)}
            summary["game_length"] = (metrics.get("game.turns") or {}).get("mean")
            summary["trades_per_game"] = (metrics.get("game.trades") or {}).get("mean")
            summary["control_changes"] = {
                "game_length": (metrics.get("game.turns.change") or {}).get("mean"),
                "trades_per_game": (metrics.get("game.trades.change") or {}).get("mean")}
            lines.append(f"{key}: {json.dumps(summary, sort_keys=True)}")
    if report.get("skipped"):
        lines += ["", "Skipped:"] + [f"{name}: {reason}" for name, reason in report["skipped"].items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prefix", choices=("trade-theories", "trade-bank-p5"), default="trade-theories")
    parser.add_argument("--specs", type=Path,
                        help="pre-registered specs, to list the ones not finished yet")
    parser.add_argument("--stages", nargs="+")
    parser.add_argument("--maps", nargs="+", default=["base", "ns", "fi"])
    parser.add_argument("--replay", action="store_true", help="per-trade ETB gains and latencies (slower)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--txt", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.specs = args.specs or repo / "experiments" / "specs" / args.prefix
    args.stages = args.stages or (["r", "sp"] if args.prefix == "trade-bank-p5"
                                  else ["r1", "b", "a", "c", "d"])
    if args.prefix == "trade-bank-p5":
        args.json = args.json or repo / "work" / "trade-bank" / "p5-analysis.json"
        args.txt = args.txt or repo / "work" / "trade-bank" / "p5-analysis.txt"
        args.replay = True
    report = {}
    for stage in args.stages:
        for arm in arms_in(args.root, stage, args.maps, args.prefix):
            key = f"{stage}/{arm}"
            per_map = {short: analyze_arm(args.root, stage, arm, [short], args.replay, args.workers, args.prefix)
                       for short in args.maps}
            pooled = analyze_arm(args.root, stage, arm, args.maps, args.replay, args.workers, args.prefix)
            arm_verdict = (p5_verdict(pooled["metrics"]) if args.prefix == "trade-bank-p5" and stage == "r"
                           else verdict(key, pooled["metrics"]) if stage != "d" and args.prefix == "trade-theories"
                           else None)
            report[key] = {"pooled": pooled, "per_map": per_map,
                           "verdict": arm_verdict}
            print(key, json.dumps(report[key]["verdict"]), file=sys.stderr)
            if args.prefix == "trade-bank-p5":
                print(key, json.dumps(report[key]["verdict"]))
    skipped = expected_skips(args.specs, args.root, args.stages, args.maps, args.prefix)
    for arm in report.values():
        skipped.update(arm["pooled"]["skipped"])
    report["skipped"] = dict(sorted(skipped.items()))
    for name, reason in report["skipped"].items():
        print(f"skipped {name}: {reason}", file=sys.stderr)
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    else:
        print(text)
    if args.txt:
        args.txt.parent.mkdir(parents=True, exist_ok=True)
        args.txt.write_text(p5_text(report))


if __name__ == "__main__":
    main()
