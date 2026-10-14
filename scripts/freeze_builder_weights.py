"""Freeze the validated per-arm winners of the Builder tuning study into bundled weight files.

Reads work/builder-tuning-20261006/validation/validation.json, picks per arm the
finalist with the highest validation fitness (registered rule), and writes
src/catan_engine/builder_weights/tuned-{fixed,phased}-20261006.json plus the
external holdout manifest experiments/builder-tuning-external-holdout.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
TUNING = TREE.parents[0]
WEIGHTS = TREE / "src/catan_engine/builder_weights"


def main():
    validation = json.loads((TUNING / "validation/validation.json").read_text())
    rows = list(zip(validation["candidates"], validation["fitness"]))
    chosen = {}
    for arm in ("fixed", "phased"):
        finalists = [(s["fitness"], c) for c, s in rows if c.get("arm") == arm]
        fit, cand = max(finalists, key=lambda f: f[0])
        doc = {"format": "builder-weights-v1", "name": f"tuned-{arm}-20261006",
               "source": (f"CMA-ES study work/builder-tuning-20261006 ({cand['label']}, validation fitness "
                          f"{fit:.4f}; docs/benchmarks/builder-tuning-2026-10-06.md). Research only."),
               "x": cand["x"]}
        if arm == "fixed":
            doc["weights"] = cand["early"]
        else:
            doc.update(progress="lead-vp-v1", early=cand["early"], late=cand["late"])
        path = WEIGHTS / f"tuned-{arm}-20261006.json"
        path.write_text(json.dumps(doc, indent=2) + "\n")
        chosen[arm] = (cand["label"], fit, path)
        print(arm, cand["label"], round(fit, 4), path.relative_to(TREE))
    focals = [{"label": "default", "file": "stock"}]
    for label, name in (("prior3p", "prior-3p-20261005.json"), ("prior4p", "prior-4p-20261005.json"),
                        ("fixed", "tuned-fixed-20261006.json"), ("phased", "tuned-phased-20261006.json")):
        focals.append({"label": label, "file": name,
                       "sha256": hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest()})
    manifest = {"study": "builder-tuning-2026-10-06", "focals": focals,
                "note": "Focal set frozen after validation, before any holdout game."}
    (TREE / "experiments/builder-tuning-external-holdout.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
