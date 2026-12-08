#!/bin/bash
# 작업기를 가짜 보들 서버에 붙여 끝까지 돌려 본다. 이 기계 안에서만 주고받는다.
#   worker-test.sh <녹음 파일> [사람 수]
#
# 하는 일: 가짜 보들 서버를 띄워 녹음을 일감으로 넣고 → 작업기가 가져가 분석해 올리고 →
# 가짜 서버가 일감판(역할과 글자 수. 대화 내용은 없다)을 찍고 끝난다.
# 자동 실행으로 떠 있는 서버는 건드리지 않는다. 그 옆에서 모델을 한 벌 더 올려 잠깐 돈다.
set -eu
ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
[ -f "$ROOT/env" ] || { echo "설정 파일이 없습니다. setup.sh 를 먼저 돌리세요." >&2; exit 1; }
set -a; . "$ROOT/env"; set +a
AUDIO=${1:?녹음 파일을 주세요}
SPEAKERS=${2:-2}
PORT=${FAKE_BODEUL_PORT:-8090}
[ -f "$AUDIO" ] || { echo "그런 파일이 없습니다: $AUDIO" >&2; exit 1; }

# 이번 시험에만 쓰는 열쇠와 임시 폴더. 끝나면 지운다.
export VOICE_WORKER_KEY=$(openssl rand -hex 32)
export VOICE_WORKER_URL="http://127.0.0.1:$PORT"
export VOICE_WORKER_ALLOW_LOCAL_HTTP=1
export VOICE_WORKER_POLL_SECONDS=2
export TMPDIR=$(mktemp -d "$ROOT/tmp/worker-test.XXXXXX")
WORKER_LOG="$TMPDIR/worker.log"

WORKER_PID=""
FAKE_PID=""
cleanup() {
  for pid in "$FAKE_PID" "$WORKER_PID"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
    [ -n "$pid" ] && wait "$pid" 2>/dev/null || true
  done
  rm -rf "$TMPDIR"
}
trap cleanup EXIT

"$ROOT/venv/bin/voice-fake-bodeul" --port "$PORT" --audio "$AUDIO" --speakers "$SPEAKERS" --exit-when-done &
FAKE_PID=$!
"$ROOT/venv/bin/voice-worker" > "$WORKER_LOG" 2>&1 &
WORKER_PID=$!
echo "작업기를 띄웠습니다(모델을 올리는 중). 일감이 끝날 때까지 기다립니다."

# 가짜 서버는 일감이 끝나면 스스로 꺼진다. 그 전에 작업기가 죽으면 기다릴 까닭이 없다.
STATUS=0
while kill -0 "$FAKE_PID" 2>/dev/null; do
  if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "작업기가 도중에 죽었습니다." >&2
    kill "$FAKE_PID" 2>/dev/null || true
    STATUS=1
    break
  fi
  sleep 1
done
wait "$FAKE_PID" 2>/dev/null || STATUS=$?
FAKE_PID=""

echo
echo "작업기 로그"
sed 's/^/  /' "$WORKER_LOG"
if [ "$STATUS" = 0 ]; then
  echo
  echo "됐습니다: 가져가기 → 분석 → 결과 올리기가 끝까지 돌았습니다."
else
  echo
  echo "일감이 완료되지 못했습니다. 위 로그를 보세요." >&2
fi
exit "$STATUS"
