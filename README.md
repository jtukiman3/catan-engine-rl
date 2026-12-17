# Catan Engine RL

A deterministic, multi-agent **machine learning and game-AI research environment** for hex-grid resource-trading strategy games — covering **Base**, **Seafarers**, **Cities & Knights (C&K)**, and **Combined (Seafarers + C&K)** rulesets for **3–6 players**, backed by a zero-dependency Python engine and an optional **Rust (PyO3)** native backend.

> **Disclaimer:** This is an independent, non-commercial AI/ML research project. It is not affiliated with, endorsed by, or sponsored by Catan GmbH, Asmodee, or any rights holder. No official artwork, logos, or rulebook text are redistributed in this repository.

---

## Why This Project Exists

Most board-game RL testbeds stop at the 4-player base game with simplified rules or no domestic trading. This repository implements the full rules surface — including hidden hands, maritime & domestic trading, variable-length structured action templates, knight/barbarian dynamics, progress cards, fog-of-war island discovery, and 5–6 player paired/classic turn rules — alongside a rigorous evaluation stack designed to eliminate common simulation biases (single-board overfitting, off-policy rollout bias, and dice variance).

### Core Capabilities

| Area | What's Implemented | Key Modules |
| --- | --- | --- |
| **Rules Engine & RL Boundary** | Deterministic `SeafarersEnv` with strict per-seat partial observability, replay fingerprinting, and exact Python ↔ Rust parity | `rl.py`, `seafarers.py`, `visibility.py`, `rust_backend.py`, `native/` |
| **Reproducible Experiments** | Spec-driven parallel experiment runner, seeded random boards, isolated dice RNG (common random numbers), `policy_hash` + `behavior_hash` tracking, and verified box scores | `experiments.py`, `fingerprints.py`, `game_stats.py`, `overfit.py` |
| **Setup & Policy Learning** | Conditional-logit initial-placement models, 1-ply `SnakeSetup` lookahead, CMA-ES weight optimization, and regime-gated dynamic objectives | `initial_placement_*.py`, `builder_params.py`, `dynamic_*.py`, `bot_catalog.py` |
| **Search & Value Models** | Determinized PUCT / MCTS search, residual linear + MLP win-probability models (`V_ck`), and sequence-value experiments | `expansion_mcts*.py`, `seafarers_search.py`, `ck_value.py`, `state_value_mlp.py` |
| **Negotiation & Trading** | Turns-to-build & C&K domestic trade negotiators, counterfactual trade-bank labeling, and acceptance auditing | `trader.py`, `ck_trader.py`, `trade_bank*.py`, `trade_theories.py` |
| **Measurement & Compression** | Luck-adjusted conditional-logit Elo, state-compression pipelines, and variance-reduced policy evaluation | `measure/`, `compression/`, `decision_bank.py`, `luck.py` |

---

## Selected Research Findings

All results below come from seat-rotated, random-board evaluations with board-clustered 95% bootstrap confidence intervals (`catan_engine.experiments`). Full writeups and plots live in [docs/benchmarks/](docs/benchmarks/).

| Study | Mode | Headline Result | Report |
| --- | --- | --- | --- |
| **C&K Setup v2 + Snake Lookahead** | Base + C&K (3p/4p) | `+36 Elo` `[+15, +59]` (4p, 1,440g) and `+55 Elo` `[+22, +88]` (3p, 960g) vs. frozen room baseline; cuts first barbarian attack city loss `38.6% → 25.6%`; transfers cleanly to MCTS (`+61 Elo`) | [ck-setup-v2-and-anatomy](docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.md) |
| **Base Setup v2 × Trading Interaction** | Base (3p/4p) | `+30 Elo` (4p) / `+37 Elo` (3p) without trading, but edge vanishes (`-1 Elo`) when all seats trade heavily (15.1 trades/game repairs weak openings) | [setup-v2-and-ck-trading](docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md) |
| **C&K Domestic Trading (`CKNegotiator`)** | Base + C&K (3p/4p) | `+62 Elo` `[+34, +91]` vs. no-trade v1 control; `6.8` valid trades/game with `0` illegal actions; lowers Attack #1 city loss `32.7% → 26.7%` | [setup-v2-and-ck-trading](docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md) |
| **Regime-Gated Search Scaling** | Base / C&K / Combined (3p–6p) | Search over dynamic-objective Builder beats Carbon reference across player counts: `+14.4pp` (C&K 3p), `+11.2pp` (C&K 4p), `+9.4pp` (C&K 6p), `+9.2pp` (Base 5p) | [dynamic-ck-multimap-56p](docs/benchmarks/dynamic-ck-multimap-56p-2026-12-05.md) |
| **Value Calibration & Off-Policy Bias** | Base + C&K (4p) | 5-fold board-grouped OOF log-loss drops from `0.5058` (VP share) to `0.4188` (Residual Linear + 2×48 MLP); empirically demonstrates truncated-rollout bias vs. full-game win rate | [carbon-v2-campaign](docs/benchmarks/carbon-v2-campaign-2026-12-04.md) |
| **Seafarers Fog Exploration & Marginal Routes** | Seafarers (4p) | Marginal route scoring yields `+10.6pp` (New Shores) and `+22.2pp` (Four Islands); fog-value exploration adds `+9.5pp` (Fog Islands) and lifts off-home settling `3% → 43%` | [seafarers-explore](docs/benchmarks/seafarers-explore-2026-11-24.md), [POLICIES.md](docs/POLICIES.md) |

---

## Quick Start

### 1. Environment Setup

Requires **Python 3.12+**. The core rules engine has **no external runtime dependencies** (stdlib only). Optional extras enable analysis, compression, and PyTorch research scripts:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Optional extras:
pip install -e ".[analysis]"      # numpy, pandas, matplotlib
pip install -e ".[compression]"   # numpy, scipy, scikit-learn
pip install -e ".[research]"      # numpy, torch
```

### 2. Python RL Loop

`SeafarersEnv` provides a deterministic, step-by-step multi-agent interface with strict per-seat visibility and replay verification:

```python
from catan_engine.rl import RandomPolicy, SeafarersEnv

env = SeafarersEnv("new-shores", players=4, cities_knights=True, max_steps=5000)
obs = env.reset(seed=17)
policies = [RandomPolicy(seed, favor_building=True) for seed in range(env.players)]

while env.actor is not None:
    actor = env.actor
    action = policies[actor].choose_action(obs)
    obs = env.step(actor, action)["observation"]

record = env.replay_record()
SeafarersEnv.replay(record)  # verifies exact final state fingerprint
```

### 3. Standardized Experiments & Policy Fingerprinting

Run a reproducible, seat-rotated experiment from a JSON spec in [experiments/specs/](experiments/specs/):

```bash
PYTHONPATH=src python -m catan_engine.experiments run \
  experiments/specs/smoke-base3p.json \
  --output work/smoke-base3p

PYTHONPATH=src python -m catan_engine.experiments report work/smoke-base3p
```

Fingerprint any policy to track exact code/model provenance (`policy_hash`) and behavioral identity on a fixed 100-position bank (`behavior_hash`):

```bash
PYTHONPATH=src python -m catan_engine.experiments fingerprint builder --rules base3p
```

### 4. Headless CLI & Position Inspection

```bash
# 200 seat-rotated games on base 3p
PYTHONPATH=src python -m catan_engine.headless run --scenario base \
  --seed-range 1:201 --policies builder,weighted,random --rotate \
  --output work/quick-bench

# Inspect a game state from a single seat's private perspective
PYTHONPATH=src python -m catan_engine.headless show --seed 5 --steps 200 --as-player 0
```

### 5. Optional Rust Native Backend

Build the optional PyO3/Rust rules engine (requires a Rust toolchain) for faster rollouts with identical observation/action contracts across all four modes:

```bash
python scripts/build_native.py
PYTHONPATH=src python -m catan_engine.headless run --backend rust \
  --scenario base --seed-range 1:51 --policies builder,weighted,random --output work/rust-bench
```

See [docs/RUST_BACKEND.md](docs/RUST_BACKEND.md) for the JSON-lines agent API, backend parity checks (`scripts/diff_backends.py`), and throughput benchmarks.

---

## Repository Layout

```text
.
├── src/catan_engine/     # Core engine, RL env, policies, search, trading, compression & measurement
│   ├── compression/      # State compression representations and reporting
│   ├── measure/          # Variance-reduced evaluation & luck-adjusted Elo
│   ├── models/           # Frozen model checkpoints (JSON/NPZ weights)
│   ├── builder_weights/  # CMA-ES & prior Builder parameter sets
│   ├── initial_placement_weights/  # Fitted opening-placement models
│   └── seafarers_web/    # Optional browser visualizer / playtest UI (WIP)
├── native/               # Optional Rust (PyO3) rules backend
├── experiments/          # Reproducible JSON experiment specs, decision banks & holdout ledger
├── docs/                 # Technical documentation, design specs & empirical benchmark reports
│   ├── benchmarks/       # Dated experiment writeups, summary JSONs & diagnostic plots
│   ├── design/           # Architectural design specs (compression, measurement, sequence value)
│   └── research/         # Chronological methodology & experiment notebook
├── scripts/              # Build tools and organized ML/RL research scripts (see scripts/README.md)
│   ├── training/         # CMA-ES tuning, value-network training & weight freezing
│   ├── rl/               # Online/critic/menu RL, PPO, MCTS/RHEA planning & audits
│   ├── compression/      # State-compression, sequence-value & measurement validation scripts
│   ├── experiments/      # Campaign runners, spec generators & mode diagnostics
│   ├── plotting/         # Benchmark chart generation
│   └── ui/               # Optional UI checks & profiling
├── tests/                # Comprehensive pytest suite (170+ test modules)
└── examples/             # Minimal usage examples
```

For a full guide to the documentation, see [docs/README.md](docs/README.md).

---

## Running Tests

```bash
pytest
```

The test suite covers rules conformance across Base, Seafarers, Cities & Knights, and Combined modes (3–6 players), Python ↔ Rust parity, policy fingerprinting, replay determinism, state compression, trading invariants, and search/learning modules.

---

## Optional Interactive Visualizer (Work-in-Progress)

Although this repository is primarily an ML/AI research project, it also includes an experimental browser UI (`SeafarersGame` server) useful for visually inspecting boards, replaying matches, and playtesting trained bots. The UI is unfinished and not the main focus of the project, but can be launched locally with:

```bash
PYTHONPATH=src python -m catan_engine.seafarers_server
# Open http://127.0.0.1:8766
```

Use `--backend rust --port 8877` to run it against the compiled Rust backend.

---

## License

MIT — see [LICENSE](LICENSE).
