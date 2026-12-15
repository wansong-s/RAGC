#!/usr/bin/env bash
# Run from any directory. Pass extra options to the selected Python benchmark.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python}"
task="${1:-all}"
if (( $# )); then shift; fi

usage() {
    echo "Usage: bash run.sh [plan|check|all|classification|segmentation|detection|operators] [options]"
    echo "Use plan to preview the model suite, or operators --dry-run for the operator grid."
}

case "$task" in
    -h|--help|help) usage; exit 0 ;;
    plan) action=(--dry-run); task=all ;;
    check) action=(--check-only); task=all ;;
    all|classification|segmentation|detection|operators)
        action=(--run)
        for option in "$@"; do
            case "$option" in
                --run|--dry-run|--check-only) action=(); break ;;
            esac
        done
        ;;
    *) usage >&2; exit 2 ;;
esac

if [[ "$task" == operators ]]; then
    exec "$python_bin" -u -m benchmarks.benchmark_ragc "${action[@]}" --tune \
        --methods fused --execution both --input-refresh none --num-gpus 1 \
        --batch-sizes 1 128 --feature-sizes 56x56 --channels 256 --ragc-k 1 2 4 8 \
        --precisions fp16 --output-dir "output/operators/$(date +%Y%m%d_%H%M%S)_$$" "$@"
fi

# The model runner selects device-specific precision, methods and execution modes.
exec "$python_bin" -u -m benchmarks.benchmark_end_to_end "${action[@]}" \
    --task "$task" --input-refresh none --tune "$@"
