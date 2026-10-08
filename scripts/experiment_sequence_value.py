#!/usr/bin/env python3
"""Sequence value model, rungs 0-2: does game history predict wins beyond a snapshot?

Stages (deterministic, resumable; run in order):
  extract   re-walk the replays of each seqval-* experiment into per-turn rows
  fit       train constant, vp_only, linear, linear+traj, mlp+traj and gru (3 seeds each)
  evaluate  held-out metrics, paired game bootstraps and the pre-registered verdict
  report    REPORT.md + report.json from stored evaluation only

Spec: docs/superpowers/specs/2026-10-08-sequence-value-design.md
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import sequence_value_data as svd  # noqa: E402

SPECS = ("seqval-bbb", "seqval-bww", "seqval-bbw", "seqval-bwr")
DEFAULT_OUTPUT = ROOT / "work" / "sequence-value-20261008"


def stage_extract(args) -> None:
    for name in args.specs:
        experiment_dir = Path(args.experiments) / name
        if not (experiment_dir / "spec.json").exists():
            raise SystemExit(f"{experiment_dir} has no spec.json; run the experiment first")
        summary = svd.extract_experiment(experiment_dir, Path(args.output) / name, workers=args.workers,
                                         chunk=args.chunk)
        print(json.dumps(summary, sort_keys=True))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    sub = parser.add_subparsers(dest="stage", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--experiments", default=str(ROOT / "work" / "experiments"))
    extract.add_argument("--specs", nargs="+", default=list(SPECS))
    extract.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    extract.add_argument("--chunk", type=int, default=50)
    extract.set_defaults(run=stage_extract)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
