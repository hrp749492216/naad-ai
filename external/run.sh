#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
base=${NAAD_BASE_PYTHON:-$root/.venv-baseline/bin/python}
if [[ $# != 3 ]]; then
    echo 'Usage: external/run.sh prepare|evaluate BENCHMARK_OUTPUT EXTERNAL_DIRECTORY' >&2
    exit 2
fi
export NAAD_OUTPUT=$(realpath "$2")
mkdir -p "$3"
export NAAD_EXTERNAL=$(realpath "$3")
threads=$(nproc)
export OMP_NUM_THREADS=${NAAD_THREADS:-$((threads > 2 ? threads - 2 : 1))}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
case "$1" in
    prepare)
        nice -n 10 "$base" "$root/external/fetch.py"
        if [[ ! -x "$root/.venv-score/bin/python" ]]; then uv venv --python 3.14 "$root/.venv-score"; fi
        uv pip install --python "$root/.venv-score/bin/python" 'pyannote.metrics==4.3.0'
        ;;
    evaluate)
        exec 9>"$root/.gpu.lock"
        flock -n 9 || { echo 'Another Naad AI GPU job is running.' >&2; exit 1; }
        export HF_HUB_OFFLINE=1
        nice -n 10 "$base" "$root/external/infer.py"
        nice -n 10 "$base" "$root/external/anchors.py"
        nice -n 10 "$root/.venv-score/bin/python" "$root/external/score.py"
        ;;
    *) echo 'Use prepare or evaluate.' >&2; exit 2 ;;
esac
