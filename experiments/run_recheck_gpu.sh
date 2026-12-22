#!/usr/bin/env bash
# Refit, on a CUDA machine and in float64, every joint fit that the float32
# distance bug may have derailed (fixed Dec 2026: src/flowsne/distances.py,
# tests/test_float32_gradient.py), and the gauge-exact affinity next to them.
#
#   0. preflight: CUDA is there, the fix is in this copy (tests)
#   1. rpe1_rs, rpe1_ds, rpe1_gx: RPE1 cell cycle (paper Table 2), row-stochastic /
#      balanced / gauge-exact input, 2-D and 10-D, 3 seeds, both velocities;
#      field-only fits on the frozen 2-D symmetric layout for ds and gx
#   2. pancreas: full pancreas, all rows of sc_table.py, 3 seeds; gauge-exact too
#   3. toys: gauge-exact input (gx; gx2: twice the drift weight) on the four
#      synthetic flows and the pancreas subsample, and the default balanced input
#      warm-started from its symmetric layout (the other default fits are Table 1's)
#
# Usage, from anywhere:   bash experiments/run_recheck_gpu.sh
# Settings (environment variables, defaults in brackets):
#     PARTS   what to run          ["rpe1_rs rpe1_ds rpe1_gx pancreas toys"]
#     SEEDS   seeds                ["0 1 2"]
#     DIMS    RPE1 map dimensions  ["2 10"]
#     DEVICE  [cuda]   DTYPE [float64]   ITERS  pancreas joint fits [6000]
#     RPE1_ITERS   RPE1 fits [2000]
# Data: single_cell/data/rpe1.npz is in git; pancreas.npz is rebuilt by scVelo if
# missing (download, needs scvelo + scanpy), else the pancreas fits are skipped.
# RPE1 fits are saved one by one: run the script again to resume. All RPE1 output
# goes to new folders (rpe1_results/gpu_*); the pancreas part rewrites
# baselines/results/pancreas_full_seed*, the gauge-exact fits
# baselines/results/gauge_exact/.
#
# Send back: flowsne_recheck_results.tgz (written at the end, in the project folder).
set -euo pipefail
cd "$(dirname "$0")/.."

PARTS=${PARTS:-"rpe1_rs rpe1_ds rpe1_gx pancreas toys"}
SEEDS=${SEEDS:-"0 1 2"}; DIMS=${DIMS:-"2 10"}
DEVICE=${DEVICE:-cuda}; DTYPE=${DTYPE:-float64}
ITERS=${ITERS:-6000}; RPE1_ITERS=${RPE1_ITERS:-2000}
export PYTHONUTF8=1
SC=experiments/single_cell; BL=experiments/baselines
LOG=recheck_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "log: $LOG  PARTS=$PARTS  SEEDS=$SEEDS  DIMS=$DIMS  $DEVICE $DTYPE"
has() { case " $PARTS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

echo "== preflight ($(date))"
if [ "$DEVICE" = cuda ]; then
    python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print(torch.__version__, torch.cuda.get_device_name())"
fi
python -c "import pytest" 2>/dev/null || { echo "!! pip install pytest"; exit 1; }
python -m pytest tests/test_float32_gradient.py tests/test_gauge_exact.py -q
[ -f $SC/data/rpe1.npz ] || { echo "!! $SC/data/rpe1.npz is missing (it is in git)"; exit 1; }
PANC=1
if [ ! -f $SC/data/pancreas.npz ] && ! python -c "import scvelo, scanpy" 2>/dev/null; then
    PANC=0; echo "!! no $SC/data/pancreas.npz and no scvelo to rebuild it: SKIPPING ALL PANCREAS FITS"
fi

rpe1() {  # tag, options
    local tag=$1; shift
    echo "== RPE1, $tag ($(date))"
    python -u $SC/rpe1_repr.py --dims $DIMS --seeds $SEEDS --iters "$RPE1_ITERS" --device "$DEVICE" --dtype "$DTYPE" --tag "$tag" "$@"
}
frozen() { case " $DIMS " in *" 2 "*) python -u $SC/rpe1_frozen.py --tag "$1" --seeds $SEEDS --device "$DEVICE" ;; esac; }

if has rpe1_rs; then rpe1 gpu_rs; fi
if has rpe1_ds; then rpe1 gpu_ds --balanced; frozen gpu_ds; fi
if has rpe1_gx; then rpe1 gpu_gx --balanced --gauge-exact; frozen gpu_gx; fi
if has pancreas && [ $PANC = 1 ]; then
    echo "== pancreas, full ($(date))"
    python -u $SC/sc_table.py pancreas --seeds $SEEDS --iters "$ITERS"
    for s in $SEEDS; do python -u $BL/gauge_exact.py run --dataset pancreas_full --seed "$s" --arms gx; done
fi
if has toys; then
    echo "== toys, gauge-exact ($(date))"
    SETS="sphere swiss cycle counter"; [ $PANC = 1 ] && SETS="$SETS pancreas"
    for d in $SETS; do for s in $SEEDS; do
        python -u $BL/gauge_exact.py run --dataset "$d" --seed "$s" --arms gx gx2
        python -u $BL/gauge_exact.py run --dataset "$d" --seed "$s" --arms ds --fits sym joint_ws
    done; done
    python $BL/gauge_exact.py report > $BL/results/gauge_exact/REPORT.md
fi

shopt -s nullglob
tar czf flowsne_recheck_results.tgz recheck_*.log $SC/rpe1_results/gpu_* $BL/results/gauge_exact $BL/results/pancreas_full_seed*
echo "== done ($(date)): send back $PWD/flowsne_recheck_results.tgz"
