#!/bin/bash
# 이 기계에서 녹음 하나를 분석하는 데 걸리는 시간을 단계별로 잰다.
#   measure.sh <녹음 파일> [--speakers 2] [--compute-types int8,float32] [--threads 4,8]
set -eu
ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
[ -f "$ROOT/env" ] || { echo "설정 파일이 없습니다. setup.sh 를 먼저 돌리세요." >&2; exit 1; }
set -a; . "$ROOT/env"; set +a
exec "$ROOT/venv/bin/python" "$(dirname "$0")/measure.py" "$@"
