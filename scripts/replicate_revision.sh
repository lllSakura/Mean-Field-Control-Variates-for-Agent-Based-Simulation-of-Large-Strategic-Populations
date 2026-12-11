#!/usr/bin/env bash
# Replication pipeline of the revised paper (run from the repository root).
#   bash scripts/replicate_revision.sh outputs   # regenerate every table body, values.tex and the figures from the
#                                                # shipped result files (seconds; reproduces the paper exactly)
#   bash scripts/replicate_revision.sh summaries # recompute the summary files from the shipped per-replication outputs
#   bash scripts/replicate_revision.sh all       # rerun every revision experiment, then summaries and outputs
# Stages skip outputs that already exist; delete a file to force its recomputation. Seeds are fixed in the code, so a
# rerun on the same platform and library versions reproduces the shipped per-replication outputs exactly; on other
# platforms results agree up to Monte Carlo error. Timing is single-threaded and machine dependent.
set -euo pipefail
export PYTHONPATH="$(pwd)" NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
REV=results/rev; ARCH=results; OUT=results/paper_outputs_rev
NS=100,316,1000,3162,10000,31623,100000,316228,1000000

experiments() {
  # E1: scaling of the count-based controls (10,000 replications per N, chunks of 1,000)
  for tag in braess_t6 sioux_t0 ride_t0 sir_t1 siouxbpr_t0; do
    python -m mfcv.rev_e1 $tag $NS 10000 1000 $REV/e1c
  done
  # Sioux Falls with the four largest destinations (inputs, then scaling runs)
  python -m mfcv.rev_summaries siouxtop $REV && cp $REV/siouxtop/siouxtop_t0.npz data/
  python -m mfcv.rev_e1 siouxtop_t0 1000,10000,100000 10000 1000 $REV/siouxtop/e1c
  # E2: inexact weights (4,000 replications per N)
  python -m mfcv.rev_eps braess braess_t6 1000,10000,100000 4000 $REV/eps
  python -m mfcv.rev_eps sir sir_t1 1000,10000,100000 4000 $REV/eps
  # E3: design selection (prep; reference: pilot 5,000 + 60,000 in chunks of 5,000; pool: 20,000 in chunks of 5,000;
  # CRN: 2,000 agent-level replications in chunks of 500 with common seeds across designs)
  BT=0,1,2,3,4,5,6,7,8,9,10,11,12; ST=0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,6
  python -m mfcv.rev_design prep braess $BT $REV/design
  python -m mfcv.rev_design ref braess $BT 20,50,100,200,500,1000 5000 60000 5000 $REV/design
  python -m mfcv.rev_design pool braess $BT 20,50,100,200,500,1000 20000 5000 $REV/design
  python -m mfcv.rev_design crn braess $BT 100,1000 2000 500 $REV/design
  python -m mfcv.rev_design prep sir $ST $REV/design
  python -m mfcv.rev_design ref sir $ST 50,100,200,500,1000 5000 60000 5000 $REV/design
  python -m mfcv.rev_design pool sir $ST 50,100,200,500,1000 20000 5000 $REV/design
  python -m mfcv.rev_design crn sir $ST 100,1000 2000 500 $REV/design
  # diagnostics, multi-start checks, agent-level reruns with recorded seeds
  python -m mfcv.rev_summaries diag $REV
  python -m mfcv.rev_summaries agent $REV
  # timing at matched N (single core, otherwise idle machine)
  for tag in braess_t6 sioux_t0 ride_t0 sir_t1; do
    python -m mfcv.rev_timing $tag 1000,10000,100000 9 0.6 $REV/timing/timing.json
  done
}

summaries() {
  python -m mfcv.rev_summaries e1c $REV
  python -m mfcv.rev_summaries eps $REV
  python -m mfcv.rev_summaries design $REV
}

outputs() {
  mkdir -p $OUT/figs
  python -m mfcv.rev_outputs $REV $ARCH $OUT
  python -m mfcv.rev_figures $REV $ARCH $OUT/figs
}

case "${1:-outputs}" in
  outputs) outputs ;;
  summaries) summaries ;;
  all) experiments; summaries; outputs ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
