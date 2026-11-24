"""Observational port value: does a port pay off with matching income?

Reads an experiment directory (``work/experiments/<name>/``: ``games.jsonl.gz``
plus ``replays/``), re-walks every completed game's replay in the Python engine
and records per player-game:

- after setup (the first moment the phase is no longer ``setup_*``): ports
  touched (generic 3:1 / 2:1 by resource), expected income per material
  (pips/36 per roll, ``headless.production``: robber hex excluded, C&K cities
  yield their commodity), ``income_pips`` (36 x total income), ``port_gain``;
- at the end: ports held, final ``port_gain``, and whether the seat won;
- from the stored box score: bank trades by rate (harbor use).

``port_gain = sum_r income_r * (1/rate_r - 1/4)`` over the five resources, with
``rate_r`` from ports alone (2 for a matching 2:1 port, 3 with any generic port,
else 4): the extra cards per roll if every produced card of a resource went to
the bank at the port rate instead of 4:1. It is the Builder feature of the same
name (``builder_features.Position.feature_values``), in ``income_total`` units.

Outputs ``port_synergy.json`` (rows + summary) and ``port_synergy.md``: win rate
by port_gain group (no gain, then terciles of positive gain), and logistic
regressions of win on income pips + port_gain (+ seat, + policy when mixed),
plus a variant that also has an any-port indicator, with board-clustered
bootstrap intervals on the port_gain coefficient and on its exchange rate
``beta_port_gain / (36 * beta_pips)`` (how many produced cards one
port-converted card is worth). Observational: placements are chosen by the
bots, so this is association, not a causal port value.

Scope: Python-engine replays of any scenario the engine replays (base, Cities &
Knights, Seafarers maps). C&K commodities get the generic-port rate in the
engine but are left out of port_gain (resources only, as in the Builder
feature); Seafarers GOLD income is reported but has no port rate. Native
(Rust) replays are skipped and counted.

    PYTHONPATH=src python scripts/port_synergy.py work/experiments/NAME [--output DIR] [--workers N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

from catan_engine.headless import production
from catan_engine.rl import SeafarersEnv, check_board_algorithm
from catan_engine.seafarers import RESOURCE_NAMES

VERSION = 1


def _ports(game, seat: int) -> list[str]:
    return sorted("3:1" if p.resource is None else f"2:1 {p.resource.name}" for p in game._ports_for(seat))


def _rates(ports: list[str]) -> dict[str, int]:
    return {r: 2 if f"2:1 {r}" in ports else 3 if "3:1" in ports else 4 for r in RESOURCE_NAMES}


def port_gain(income: dict[str, float], ports: list[str]) -> float:
    rates = _rates(ports)
    return sum(income.get(r, 0.0) * (1 / rates[r] - 1 / 4) for r in RESOURCE_NAMES)


def _snapshot(game, seat: int, incomes: list[dict]) -> dict[str, Any]:
    ports = _ports(game, seat)
    income = {k: v for k, v in incomes[seat].items() if k != "total"}
    matched = sum(income.get(p.split()[1], 0.0) for p in ports if p.startswith("2:1"))
    return {"ports": ports, "income": income, "income_pips": round(36 * sum(income.values()), 4),
            "port_gain": port_gain(income, ports), "any_port": int(bool(ports)),
            "two_to_one": int(any(p.startswith("2:1") for p in ports)), "matched_2to1_income": matched}


def analyze_game(task: tuple[str, dict]) -> dict[str, Any]:
    """Player-game rows for one stored game row; ``{"skip": reason}`` when it cannot be used."""
    directory, row = task
    if row.get("outcome") != "completed":
        return {"skip": f"outcome {row.get('outcome')}"}
    path = Path(directory) / row["replay_file"]
    try:
        with gzip.open(path, "rt") as handle:
            record = json.load(handle)
    except (OSError, ValueError) as error:
        return {"skip": f"replay unreadable: {type(error).__name__}"}
    if record.get("engine") not in (None, "python"):
        return {"skip": "native replay"}
    check_board_algorithm(record)
    env = SeafarersEnv(record["scenario"], record["players"], record["max_steps"],
                       cities_knights=record.get("cities_knights", False), target_score=record.get("target_score"),
                       turn_rule=record.get("turn_rule", "paired"), domestic_trade=record.get("domestic_trade", True),
                       fast=True, board_seed=record.get("board_seed"))
    env.reset(seed=record["seed"])
    game, setup = env.game, None
    for decision in record["decisions"]:
        # Setup is over once every setup placement is made (a fog reveal can interrupt it with choose_gold).
        if setup is None and game.setup_index >= len(game.setup_order):
            incomes = production(game)
            setup = [_snapshot(game, s, incomes) for s in range(record["players"])]
        env.step(decision["player"], decision["action"])
        game = env.game
    if env.fingerprint() != record["fingerprint"]:
        return {"skip": "replay fingerprint mismatch"}
    if setup is None:
        return {"skip": "setup never finished"}
    final_incomes = production(game)
    rows = []
    for seat in range(record["players"]):
        final = _snapshot(game, seat, final_incomes)
        seat_stats = (row.get("stats") or {}).get("seats") or []
        trading = seat_stats[seat].get("trading", {}) if seat < len(seat_stats) else {}
        rows.append({"task_id": row["task_id"], "board_index": row.get("board_index"), "seat": seat,
                     "policy": row["seats"][seat], "players": record["players"], "scenario": record["scenario"],
                     "cities_knights": bool(record.get("cities_knights")), "win": int(row["winner"] == seat),
                     **{f"setup_{k}": v for k, v in setup[seat].items()},
                     "final_ports": final["ports"], "final_port_gain": final["port_gain"],
                     "bank_by_rate": trading.get("bank_by_rate", {})})
    return {"rows": rows}


# ---------- statistics (numpy only) ----------

def logistic(x: np.ndarray, y: np.ndarray, iterations: int = 50) -> np.ndarray | None:
    """Newton-Raphson logistic regression; a tiny ridge keeps separated bootstrap draws finite."""
    beta = np.zeros(x.shape[1])
    ridge = 1e-6 * np.eye(x.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        gradient = x.T @ (y - p)
        hessian = (x * (p * (1 - p))[:, None]).T @ x + ridge
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def design(rows: list[dict], with_port: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    players = max(r["players"] for r in rows)
    policies = sorted({r["policy"] for r in rows})
    names = ["intercept", "income_pips", "port_gain"] + (["any_port"] if with_port else [])
    names += [f"seat_{s}" for s in range(1, players)] + [f"policy={p}" for p in policies[1:]]
    x = np.array([[1.0, r["setup_income_pips"], r["setup_port_gain"]]
                  + ([float(r["setup_any_port"])] if with_port else [])
                  + [float(r["seat"] == s) for s in range(1, players)]
                  + [float(r["policy"] == p) for p in policies[1:]] for r in rows])
    return x, np.array([float(r["win"]) for r in rows]), names


def regression(rows: list[dict], *, with_port: bool, draws: int, seed: int) -> dict[str, Any]:
    x, y, names = design(rows, with_port)
    beta = logistic(x, y)
    if beta is None:
        return {"error": "singular design"}
    gain, pips = names.index("port_gain"), names.index("income_pips")
    boards: dict[Any, list[int]] = {}
    for i, r in enumerate(rows):
        boards.setdefault((r["board_index"], r["task_id"] if r["board_index"] is None else None), []).append(i)
    clusters = list(boards.values())
    rng = random.Random(seed)
    gains, rates = [], []
    for _ in range(draws):
        index = [i for _ in clusters for i in rng.choice(clusters)]
        b = logistic(x[index], y[index])
        if b is not None:
            gains.append(b[gain])
            if b[pips] > 0:
                rates.append(b[gain] / (36 * b[pips]))

    def interval(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) > 1 else None

    sd = float(np.std(x[:, gain]))
    return {"terms": names, "coefficients": dict(zip(names, map(float, beta))),
            "port_gain_ci95": interval(gains), "port_gain_odds_ratio_per_sd": math.exp(min(700.0, beta[gain] * sd)),
            "port_gain_sd": sd,
            "exchange_rate": float(beta[gain] / (36 * beta[pips])) if beta[pips] > 0 else None,
            "exchange_rate_ci95": interval(rates), "bootstrap_draws": draws, "clusters": len(clusters),
            "bootstrap_draws_with_positive_pips": len(rates)}


def groups(rows: list[dict]) -> list[dict[str, Any]]:
    zero = [r for r in rows if r["setup_port_gain"] <= 1e-12]
    positive = sorted((r for r in rows if r["setup_port_gain"] > 1e-12), key=lambda r: r["setup_port_gain"])
    parts = [("no port gain", zero)]
    if positive:
        cuts = [0, len(positive) // 3, 2 * len(positive) // 3, len(positive)]
        parts += [(f"positive tercile {i + 1}", positive[cuts[i]:cuts[i + 1]]) for i in range(3)]
    result = []
    for label, part in parts:
        if not part:
            continue
        gains = [r["setup_port_gain"] for r in part]
        result.append({"group": label, "n": len(part), "wins": sum(r["win"] for r in part),
                       "win_rate": sum(r["win"] for r in part) / len(part),
                       "port_gain_range": [min(gains), max(gains)],
                       "mean_income_pips": sum(r["setup_income_pips"] for r in part) / len(part),
                       "any_port_rate": sum(r["setup_any_port"] for r in part) / len(part)})
    return result


def correlation(a: list[float], b: list[float]) -> float | None:
    """Pearson correlation; None (not NaN, which is not JSON) when either side is constant."""
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize(rows: list[dict], *, draws: int, seed: int) -> dict[str, Any]:
    players = sorted({r["players"] for r in rows})
    ports = {}
    for r in rows:
        for key in ("setup_ports", "final_ports"):
            for port in set(r[key]) or {"none"}:
                cell = ports.setdefault(port, {"setup_n": 0, "setup_wins": 0, "final_n": 0, "final_wins": 0})
                cell[f"{key.split('_')[0]}_n"] += 1
                cell[f"{key.split('_')[0]}_wins"] += r["win"]
    return {"player_games": len(rows), "players": players,
            "fair_share": {str(p): 1 / p for p in players},
            "win_rate": sum(r["win"] for r in rows) / len(rows),
            "groups": groups(rows),
            "correlation_port_gain_vs_income_pips": correlation(
                [r["setup_port_gain"] for r in rows], [r["setup_income_pips"] for r in rows]),
            "by_port": ports,
            "regression": regression(rows, with_port=False, draws=draws, seed=seed),
            "regression_with_any_port": regression(rows, with_port=True, draws=draws, seed=seed)}


def markdown(name: str, summary: dict[str, Any], skipped: dict[str, int]) -> str:
    def f(v, digits=3):
        return "n/a" if v is None else f"{v:.{digits}f}"

    def ci(v, digits=3):
        return "n/a" if v is None else f"[{v[0]:.{digits}f}, {v[1]:.{digits}f}]"

    lines = [f"# Port synergy: {name}", "",
             f"{summary['player_games']} player-games (players {summary['players']}, overall win rate "
             f"{f(summary['win_rate'])}); skipped games: {skipped or 'none'}.", "",
             "port_gain = extra cards per roll from the seat's port rates on its own setup income "
             "(sum_r income_r x (1/rate_r - 1/4)); income_pips = 36 x expected cards per roll.", "",
             "| setup group | n | win rate | port_gain range | mean income pips | any port |",
             "|---|---:|---:|---|---:|---:|"]
    for g in summary["groups"]:
        lines.append(f"| {g['group']} | {g['n']} | {f(g['win_rate'])} | {f(g['port_gain_range'][0], 4)}-"
                     f"{f(g['port_gain_range'][1], 4)} | {f(g['mean_income_pips'], 2)} | {f(g['any_port_rate'], 2)} |")
    lines += ["", f"Correlation of setup port_gain with income pips: "
              f"{f(summary['correlation_port_gain_vs_income_pips'])}.", ""]
    for key, title in (("regression", "win ~ income_pips + port_gain + seat"),
                       ("regression_with_any_port", "win ~ income_pips + port_gain + any_port + seat")):
        reg = summary[key]
        if "error" in reg:
            lines += [f"**{title}**: {reg['error']}", ""]
            continue
        c = reg["coefficients"]
        lines += [f"**Logistic {title}** ({reg['clusters']} board clusters, {reg['bootstrap_draws']} bootstrap draws)", "",
                  f"- income_pips: {f(c['income_pips'], 4)} per pip",
                  f"- port_gain: {f(c['port_gain'], 2)} per card/roll, 95% CI {ci(reg['port_gain_ci95'], 2)}; "
                  f"odds ratio per SD ({f(reg['port_gain_sd'], 4)}): {f(reg['port_gain_odds_ratio_per_sd'])}",
                  f"- exchange rate (a port-converted card in produced cards): {f(reg['exchange_rate'], 2)}, "
                  f"95% CI {ci(reg['exchange_rate_ci95'], 2)}"]
        if "any_port" in c:
            lines.append(f"- any_port: {f(c['any_port'], 3)}")
        lines.append("")
    lines += ["| port (setup) | n | win rate | n (final) | win rate (final) |", "|---|---:|---:|---:|---:|"]
    for port, cell in sorted(summary["by_port"].items()):
        lines.append(f"| {port} | {cell['setup_n']} | {f(cell['setup_wins'] / cell['setup_n'] if cell['setup_n'] else None)}"
                     f" | {cell['final_n']} | {f(cell['final_wins'] / cell['final_n'] if cell['final_n'] else None)} |")
    lines += ["", "Observational: bots choose placements, so these are associations, not causal port values. "
              "Final ports include ports reached later, which also tracks winning (more settlements)."]
    return "\n".join(lines) + "\n"


def read_rows(directory: Path) -> list[dict]:
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(directory: str | Path, output: str | Path | None = None, *, workers: int = 1, draws: int = 1000,
        seed: int = 20261017, limit: int | None = None) -> dict[str, Any]:
    directory = Path(directory)
    output = Path(output) if output else directory
    games = read_rows(directory)[:limit]
    tasks = [(str(directory), row) for row in games]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(analyze_game, tasks, chunksize=4))
    else:
        results = [analyze_game(t) for t in tasks]
    rows, skipped = [], {}
    for result in results:
        if "skip" in result:
            skipped[result["skip"]] = skipped.get(result["skip"], 0) + 1
        else:
            rows.extend(result["rows"])
    if not rows:
        raise SystemExit(f"{directory}: no usable games (skipped: {skipped})")
    summary = summarize(rows, draws=draws, seed=seed)
    document = {"version": VERSION, "source": str(directory), "games": len(games), "skipped": skipped,
                "summary": summary, "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "port_synergy.json").write_text(json.dumps(document, indent=1, sort_keys=True))
    (output / "port_synergy.md").write_text(markdown(directory.name, summary, skipped))
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory")
    parser.add_argument("--output", help="where to write port_synergy.json/.md (default: the run directory)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--limit", type=int, help="analyze only the first N stored games")
    args = parser.parse_args(argv)
    document = run(args.directory, args.output, workers=args.workers, draws=args.bootstrap, seed=args.seed,
                   limit=args.limit)
    sys.stdout.write(markdown(Path(args.directory).name, document["summary"], document["skipped"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
