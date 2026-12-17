# Documentation Index

This directory documents the rules engine, ML/AI policies, evaluation methodology,
design specs, and empirical benchmark reports.

## Evaluation & Reproducibility

- [EXPERIMENTS.md](EXPERIMENTS.md) — Standardized experiment framework (`catan_engine.experiments`): JSON specs, seeded random boards, isolated dice RNG, resumable runs, and reporting.
- [POLICIES.md](POLICIES.md) — Policy version tracking (`policy_hash` + `behavior_hash`), committed decision banks, official vs. exploratory runs, and baseline changelog.
- [GAME_STATS.md](GAME_STATS.md) — Verified per-seat box score schema, card/resource accounting, and game telemetry.

## Agents, Learning & Strategy

- [BUILDER.md](BUILDER.md) — Feature-based Builder policy family, action scoring, and model provenance.
- [INITIAL_PLACEMENT.md](INITIAL_PLACEMENT.md) — Initial placement feature engineering, conditional-logit fitting, and lookahead setup (`SnakeSetup`).
- [OPENING_EXPERIMENT.md](OPENING_EXPERIMENT.md) — Opening placement methodology and experimental design.
- [TRADER.md](TRADER.md) — Domestic trade negotiation agents (`TurnsToBuildNegotiator`, `CKNegotiator`) and acceptance modeling.

## Engine, Native Backend & Rules

- [RUST_BACKEND.md](RUST_BACKEND.md) — Optional PyO3/Rust rules engine, parity verification, agent JSON-lines API, and performance benchmarks.
- [SEAFARERS_MAPS.md](SEAFARERS_MAPS.md) — Supported Base, Seafarers, Cities & Knights, and Combined maps (3–6 players) and region-grouped board randomization.
- [RULE_VERIFICATION.md](RULE_VERIFICATION.md) — Rules conformance and verification notes.
- [ENGINE_REVIEW.md](ENGINE_REVIEW.md) — Architectural review of the deterministic kernel.
- [SEAFARERS_STATUS.md](SEAFARERS_STATUS.md) — Implementation status and chronological changelog of the full-match engine.

## Design Specifications & Research Notes

- [design/](design/) — Architectural design specs for sequence value modeling, state compression, and variance-reduced measurement.
- [research/methodology.md](research/methodology.md) — Chronological research notebook covering RL, planning, MCTS, and policy-learning experiments.
- [benchmarks/](benchmarks/) — Dated empirical study reports, summary data, and diagnostic plots across Base, Seafarers, Cities & Knights, and Combined modes.
