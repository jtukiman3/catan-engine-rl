#!/usr/bin/env bash
# Studies B and C of docs/benchmarks/bias-decoupling-and-player-physics-2026-12-04.md (games + their analyses).
# Usage: scripts/run_bias_decoupling.sh WORK_DIR [STEP ...]   (steps: c1 b c2base c2ck; default all)
# Runs go to WORK_DIR/runs/<name>, analyses to WORK_DIR/results/<name>; 4 workers, OMP_NUM_THREADS=2.
set -u
W=${1:?work dir}; shift
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=(c1 b c2base c2ck)
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CATAN_EXPERIMENTS_DIR=$W/cache/experiments-home
PY="nice -n 10 ${PYTHON:-.venv/bin/python}"
log() { echo "[$(date -Is)] $*"; }
run_spec() {  # name
  local name=$1
  log "$name: run"
  $PY -m catan_engine.experiments run experiments/specs/$name.json --output $W/runs/$name --workers 4 \
      --index $W/runs/index.jsonl > $W/runs/$name.log 2>&1 || log "$name: run FAILED ($?)"
}
log "driver start at $(git rev-parse --short HEAD), dirty files: $(git status --porcelain --untracked-files=no | wc -l)"
for step in "${steps[@]}"; do
  case $step in
  c1)
    name=bias-c1-nsfast4p-balanced-2026-12-04
    run_spec $name
    $PY -m catan_engine.measure decouple $W/runs/$name --luck --draws 2000 --khb-draws 300 --out $W/results/$name \
        --cache $W/cache/measure --workers 4 > $W/results/$name-decouple.log 2>&1 && log "$name: decouple ok"
    $PY -m catan_engine.experiments dynamics $W/runs/$name --candidate catan_engine.setup_play_factorial:nsfast_learned__mcts \
        --reference catan_engine.setup_play_factorial:nsfast_learned__room --draws 2000 --out $W/results/$name/dynamics-P \
        > /dev/null 2> $W/results/$name-dynP.log && log "$name: dynamics P ok"
    $PY -m catan_engine.experiments dynamics $W/runs/$name --candidate catan_engine.setup_play_factorial:nsfast_learned__room \
        --reference catan_engine.setup_play_factorial:nsfast_generic__room --draws 2000 --out $W/results/$name/dynamics-S \
        > /dev/null 2> $W/results/$name-dynS.log && log "$name: dynamics S ok"
    ;;
  b)
    for cell in "base3p-tuned base 3 catan_engine.builder_params:port_route_tuned 250 2026120421" \
                "base4p-classicbuilder base 4 catan_engine.builder:builder_factory 200 2026120422" \
                "base4p-tuned base 4 catan_engine.builder_params:port_route_tuned 200 2026120422" \
                "ck4p-full base 4 catan_engine.builder_models:ck_room_builder_full 250 2026120423" \
                "ns4p-learned new-shores 4 catan_engine.builder_models:seafarers_room_learned_setup 250 2026120424" \
                "oc4p-learned oceania 4 catan_engine.builder_models:seafarers_room_learned_setup 250 2026120425"; do
      set -- $cell
      tag=$1; ck=""; [ "$tag" = "ck4p-full" ] && ck="--cities-knights"
      log "fork $tag: run"
      $PY -m catan_engine.measure.turn_fork run --scenario $2 --players $3 --policy $4 --boards $5 --seed $6 $ck \
          --workers 4 --out $W/runs/fork-$tag > $W/runs/fork-$tag.log 2>&1 || log "fork $tag FAILED"
      $PY -m catan_engine.measure.turn_fork analyze $W/runs/fork-$tag --draws 2000 --khb-draws 300 \
          > $W/results/fork-$tag.log 2>&1 && log "fork $tag: analysis ok"
    done
    ;;
  c2base|c2ck)
    mode=${step#c2}
    for kind in homo mixed; do
      for tag in 3p 4p 5pp 5pc 6pp 6pc; do run_spec bias-c2-$mode-$kind-$tag-2026-12-04; done
    done
    ;;
  esac
done
log "driver done"
