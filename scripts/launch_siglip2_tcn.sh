#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 5 ]; then
    printf '%s\n' '用法: launch_siglip2_tcn.sh WORK RAW NARRATION SPLIT CHECKPOINT [额外参数]' >&2
    exit 2
fi
entry=$(cd "$(dirname "$0")" && pwd)/siglip2_tcn_reproduce.py
work=$1 raw=$2 narration=$3 split=$4 checkpoint=$5
shift 5
if [ ! -d "$checkpoint" ]; then
    printf '检查点目录不可用: %s\n' "$checkpoint" >&2
    exit 1
fi
mkdir -p "$work"
lock="$work/training.lock"
if ! mkdir "$lock" 2>/dev/null; then
    printf '已有同目录的任务，锁目录: %s\n' "$lock" >&2
    exit 1
fi
trap 'rmdir "$lock"' EXIT
log=$(mktemp "$work/train.XXXXXX")
printf '%s\n' "$log"
"${PYTHON:-python3}" -u "$entry" run --work "$work" --raw "$raw" --narration "$narration" \
    --split "$split" --checkpoint "$checkpoint" "$@" 2>&1 | tee "$log"
