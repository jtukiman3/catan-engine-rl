# Scripts Directory

Core build and engine utilities stay at the top level of `scripts/`, while research, training, and analysis scripts are grouped by domain:

- **Top-level (`scripts/`)** — Core engine & dev utilities:
  - `build_native.py` — Build the optional PyO3/Rust native rules engine.
  - `diff_backends.py`, `sweep_backends.py` — Python vs. Rust parity verification.
  - `benchmark_native.py`, `engine_speed_bench.py`, `room_speed_bench.py` — Throughput benchmarks.
  - `bundle_seafarers_web.py`, `playtest-online` — Optional browser UI bundler and playtest launcher.
- **[`scripts/training/`](training/)** — CMA-ES weight tuning (`tune_builder_cma.py`, `tune_seafarers_cma.py`, `tune_dynamic_objectives.py`, `tune_dynamic_ck.py`), value-network training (`train_ck_value.py`, `train_expansion_builder.py`), and external/player-count tuning.
- **[`scripts/rl/`](rl/)** — Online RL, critic RL, menu RL, PPO, MCTS/RHEA planning labs, and diagnostic audits.
- **[`scripts/compression/`](compression/)** — State compression (`compression_*.py`), decision bank extraction, sequence-value modeling (`experiment_sequence_value.py`), and variance-reduced measurement validation.
- **[`scripts/experiments/`](experiments/)** — Experiment suite runners, spec generators, trading studies, C&K diagnostics, and Seafarers map/pace analyses.
- **[`scripts/plotting/`](plotting/)** — Matplotlib figure generators for benchmark reports.
- **[`scripts/ui/`](ui/)** — Headless UI verification and frame/view profiling for the optional browser visualizer.
