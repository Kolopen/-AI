#!/bin/bash
# 떠 있는 분석 서버에 녹음 하나를 맡기고 결과의 뼈대만 본다. 내용은 찍지 않는다.
#   try.sh <녹음 파일> [사람 수]
set -eu
ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
set -a; . "$ROOT/env"; set +a
BASE="http://127.0.0.1:${VOICE_PORT:-8080}"
AUDIO=${1:?녹음 파일을 주세요}
SPEAKERS=${2:-2}
PY="$ROOT/venv/bin/python"
OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT

echo "열쇠 없이: $(curl -s -o /dev/null -w '%{http_code}' -X POST --data-binary @"$AUDIO" "$BASE/v1/analyses/upload") (401 이어야 한다)"

ID=$(curl -fsS -X POST -H "Authorization: Bearer $VOICE_API_KEY" --data-binary @"$AUDIO" \
  "$BASE/v1/analyses/upload?speakers=$SPEAKERS" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "접수했습니다. 기다리는 중..."

STATUS=queued
for _ in $(seq 1 900); do
  curl -fsS -H "Authorization: Bearer $VOICE_API_KEY" "$BASE/v1/analyses/$ID" > "$OUT"
  STATUS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT")
  [ "$STATUS" = done ] || [ "$STATUS" = failed ] && break
  sleep 2
done

"$PY" - "$OUT" <<'PY'
import json, sys
job = json.load(open(sys.argv[1]))
result = job.get("result") or {}
meta = result.get("meta", {})
print("상태:", job["status"], "| 오류:", job.get("error"))
print("녹음", meta.get("audio_seconds"), "초 → 처리", meta.get("processing_seconds"), "초 | 맞대기:", meta.get("compare_engine"))
print("역할:", [(s["role"], round(s["confidence"], 2)) for s in result.get("speakers", [])])
draft = result.get("report_draft", {})
print("리포트 칸(글자 수):", {k: len(v) for k, v in draft.items() if isinstance(v, str) and v})
PY

curl -s -o /dev/null -X DELETE -H "Authorization: Bearer $VOICE_API_KEY" "$BASE/v1/analyses/$ID"
echo "서버에서 결과를 지웠습니다."
