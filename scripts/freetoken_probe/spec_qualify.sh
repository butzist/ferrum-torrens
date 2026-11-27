#!/usr/bin/env bash
# Qualify FreeToken's Qwen3.5 MTP path with one model-loading process at a time.
#
# Required environment:
#   FREETOKEN_REF   external FreeToken checkout (pinned 14119b8 for decision 152)
#   FREETOKEN_MODEL HF snapshot of Qwen3.6-35B-A3B-NVFP4
# Optional environment:
#   FREETOKEN_PYTHON   venv python with torch/triton (default $FREETOKEN_REF/.venv/bin/python)
#   FERRUM_PROBE_OUT   output directory (default bench/results/freetoken-spec-qualify)
#   FERRUM_PROBE_REPS  order-balanced rep count (default 1)
#   FERRUM_PROBE_SLOTS expert cache slots, equal in both arms (default 1072)
#   FERRUM_PROBE_TOKENS decoded tokens (default 128)
#   FERRUM_PROBE_K speculative steps (default 3)
#   FERRUM_PROBE_MODE mtp (real MTP arms) or contract (upstream tiny-model gate)
#   FERRUM_PROBE_CONTRACT_FILTER pytest -k filter for contract mode
#   FERRUM_PROBE_AS address-space cap in bytes (default 68719476736 = 64 GiB)
#   FERRUM_PROBE_ALLOW_LOW_MEM 1 to bypass the 24 GiB MemAvailable stop gate
#   FERRUM_PROBE_DRAFTS 1 to record proposed drafts and verify answers in each arm
#
# The reference venv follows DONE.md decision 152: uv venv --python 3.12, then
# FREETOKEN_ALLOW_CUDA_MISMATCH=1 uv pip install torch==2.14.1 triton, then
# build the extension in place with CUDA_HOME pointing at a CUDA 13.4 tree.
# Nothing in the checkout is edited by this harness.
set -euo pipefail

usage() {
  sed -n '2,23p' "$0"
}

case ${1:-} in
  -h|--help) usage; exit 0 ;;
esac

root=$(cd "$(dirname "$0")/../.." && pwd)
script="$root/scripts/freetoken_probe/spec_qualify.py"
ref=${FREETOKEN_REF:-}
model=${FREETOKEN_MODEL:-}
if [[ -z $ref || -z $model ]]; then
  echo "FREETOKEN_REF and FREETOKEN_MODEL are required" >&2
  usage >&2
  exit 2
fi
if [[ ! -d $ref/python/freetoken ]]; then
  echo "not a FreeToken checkout: $ref" >&2
  exit 2
fi
if [[ ! -d $model ]]; then
  echo "not a model directory: $model" >&2
  exit 2
fi

py=${FREETOKEN_PYTHON:-$ref/.venv/bin/python}
if [[ ! -x $py ]]; then
  echo "reference python not executable: $py" >&2
  exit 2
fi
out=${FERRUM_PROBE_OUT:-$root/bench/results/freetoken-spec-qualify}
reps=${FERRUM_PROBE_REPS:-1}
slots=${FERRUM_PROBE_SLOTS:-1072}
tokens=${FERRUM_PROBE_TOKENS:-128}
k=${FERRUM_PROBE_K:-3}
mode=${FERRUM_PROBE_MODE:-mtp}
contract_filter=${FERRUM_PROBE_CONTRACT_FILTER:-qwen3_5 and triton and False}
as_cap=${FERRUM_PROBE_AS:-68719476736}
prompt=${FERRUM_SMOKE_PROMPT_FILE:-$root/bench/prompt-clean.txt}
mkdir -p "$out"

if [[ $mode == contract ]]; then
  echo "[spec-qualify] contract mode: $contract_filter"
  cmd=("$py" "$script" contract
    --ref "$ref" --model "$model" --out "$out/contract.json"
    --filter "$contract_filter")
  if command -v prlimit >/dev/null 2>&1; then
    cmd=(prlimit --as="$as_cap" "${cmd[@]}")
  fi
  "${cmd[@]}" 2>&1 | tee "$out/contract.log"
  echo "[spec-qualify] wrote $out/contract.json"
  exit 0
fi
if [[ $mode != mtp ]]; then
  echo "unknown mode: $mode" >&2
  exit 2
fi

available_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
if (( available_kb < 24 * 1024 * 1024 )); then
  if [[ ${FERRUM_PROBE_ALLOW_LOW_MEM:-0} != 1 ]]; then
    echo "MemAvailable is ${available_kb} kB; need at least 24 GiB before a load" >&2
    exit 1
  fi
  echo "warning: MemAvailable is ${available_kb} kB; low-memory override accepted" >&2
fi

plain=()
spec=()
for ((rep = 1; rep <= reps; rep++)); do
  if (( rep % 2 == 1 )); then
    arms=(plain spec)
  else
    arms=(spec plain)
  fi
  for arm in "${arms[@]}"; do
    row="$out/$arm-r${rep}.json"
    log="$out/$arm-r${rep}.log"
    echo "[spec-qualify] rep $rep arm $arm -> $row"
    cmd=("$py" "$script" arm
      --arm "$arm" --ref "$ref" --model "$model"
      --prompt-file "$prompt" --out "$row"
      --tokens "$tokens" --k "$k" --cache-slots "$slots")
    if [[ ${FERRUM_PROBE_DRAFTS:-0} == 1 ]]; then
      cmd+=(--drafts)
    fi
    if command -v prlimit >/dev/null 2>&1; then
      cmd=(prlimit --as="$as_cap" "${cmd[@]}")
    fi
    "${cmd[@]}" 2>&1 | tee "$log"
    if [[ $arm == plain ]]; then
      plain+=("$row")
    else
      spec+=("$row")
    fi
  done
done

plain_args=()
spec_args=()
for row in "${plain[@]}"; do plain_args+=(--plain "$row"); done
for row in "${spec[@]}"; do spec_args+=(--spec "$row"); done

summary="$out/summary.json"
"$py" "$script" summarize --out "$summary" \
  "${plain_args[@]}" "${spec_args[@]}" | tee "$out/summary.log"
echo "[spec-qualify] wrote $summary"
