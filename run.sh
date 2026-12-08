#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: ./run.sh benchmark OUTPUT | scribe WAV OUTPUT | finetune BENCHMARK_OUTPUT | epochs BENCHMARK_OUTPUT" >&2
    exit 2
}
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:-}
unset NAAD_AUDIO
case "$mode" in
    benchmark|finetune|epochs) [[ $# == 2 ]] || usage; out=$2 ;;
    scribe) [[ $# == 3 && -f "$2" ]] || usage; export NAAD_AUDIO=$(realpath "$2"); out=$3 ;;
    *) usage ;;
esac
cpu_count=$(nproc)
threads=${NAAD_THREADS:-$((cpu_count > 2 ? cpu_count - 2 : 1))}
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads NUMEXPR_NUM_THREADS=$threads
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
base=${NAAD_BASE_PYTHON:-$root/.venv-baseline/bin/python}
cohere=${NAAD_COHERE_PYTHON:-$root/.venv-cohere/bin/python}
[[ -x "$base" && -x "$cohere" ]] || { echo 'Install environments using scripts/setup.sh.' >&2; exit 1; }
exec 9>"$root/.gpu.lock"
flock -n 9 || { echo 'Another Naad AI job is running in this checkout.' >&2; exit 1; }
if [[ "$mode" == finetune || "$mode" == epochs ]]; then
    [[ -f "$out/results/summary.json" ]] || { echo 'Supply the output directory from a completed benchmark.' >&2; exit 1; }
    [[ ! -e "$out/$mode" ]] || { echo "Output $out/$mode already exists. Preserve it and choose a fresh run." >&2; exit 1; }
else
    mkdir -p "$(dirname "$out")"
    mkdir "$out" || { echo 'Choose a new output directory for this run.' >&2; exit 1; }
fi
export NAAD_OUTPUT=$(realpath "$out")
mkdir -p "$NAAD_OUTPUT/results"
if [[ "$mode" == finetune || "$mode" == epochs ]]; then
    nice -n 10 "$base" -u "$root/$mode/train.py"
    if [[ "$mode" == epochs ]]; then nice -n 10 "$base" "$root/epochs/verify_checkpoint.py"; fi
    exit 0
fi
if [[ "$mode" == benchmark ]]; then nice -n 10 "$base" -u "$root/runner/speech_cuda.py" asr; fi
nice -n 10 "$base" -u "$root/runner/speech_cuda.py" diar
nice -n 10 "$cohere" -u "$root/runner/cohere_cuda.py"
if [[ "$mode" == benchmark ]]; then nice -n 10 "$base" -u "$root/runner/score_cuda.py"; fi
nice -n 10 "$base" -u "$root/runner/chosen_pipeline.py"
ollama stop medgemma2:26b-q4_K_M
