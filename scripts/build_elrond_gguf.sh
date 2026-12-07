#!/usr/bin/env bash
set -euo pipefail

# Optimize an abliterated GGUF (e.g. LFM2.5-8B-A1B) for Sulimo ("Elrond-test-llm")
# Usage:
#   ./scripts/build_elrond_gguf.sh --input <in.gguf> --output <Elrond-test-llm.sulimo.gguf> [--target haswell-avx2|alder-vnni] [--sulimo-opt <path>]

INPUT=""
OUTPUT="Elrond-test-llm.Q4_K_M.sulimo.gguf"
TARGET="haswell-avx2"
SULIMO_OPT="${SULIMO_OPT:-$(command -v sulimo-opt || true)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --sulimo-opt) SULIMO_OPT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${INPUT}" || ! -f "${INPUT}" ]]; then
  echo "Error: --input <gguf> is required and must exist." >&2
  exit 1
fi

if [[ -z "${SULIMO_OPT}" || ! -x "${SULIMO_OPT}" ]]; then
  echo "Error: sulimo-opt binary not found. Pass --sulimo-opt <path> or build Sulimo first." >&2
  exit 1
fi

echo "==> Hardware & Filesystem Probe"
"${SULIMO_OPT}" --sysinfo "$(dirname "${OUTPUT}")"

echo "==> Repacking ${INPUT} -> ${OUTPUT} (target=${TARGET}, 64B Anti-4K-Aliasing + O_DIRECT align)"
"${SULIMO_OPT}" repack --target "${TARGET}" "${INPUT}" "${OUTPUT}"

echo "==> Done: ${OUTPUT} ($(du -h "${OUTPUT}" | cut -f1))"
