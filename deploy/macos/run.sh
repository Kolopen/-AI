#!/bin/bash
# 분석 서버 또는 작업기를 띄운다. service.sh 가 등록한 자동 실행이 이 파일을 부른다. 손으로 돌려도 된다.
#
# env 의 VOICE_MODE 로 고른다.
#   server (기본)  밖에서 들어오는 요청을 기다린다 (이 기계 안에서만 듣는다)
#   worker         보들 서버에서 일감을 가져온다 (docs/worker-contract.md)
# 둘을 같이 띄우지 않는다. 모델을 두 벌 올리게 된다.
set -eu
ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
[ -f "$ROOT/env" ] || { echo "설정 파일이 없습니다: $ROOT/env  (setup.sh 를 먼저 돌리세요)" >&2; exit 1; }
set -a; . "$ROOT/env"; set +a

# 받은 녹음은 이 폴더에만 잠깐 놓인다. 서버가 강제로 죽으면 지우지 못하고 남을 수 있어서,
# 뜰 때마다 지난번 것을 치운다.
export TMPDIR="$ROOT/tmp"
mkdir -p "$TMPDIR"
chmod 700 "$TMPDIR"
rm -rf "$TMPDIR"/voice-api-* "$TMPDIR"/voice-worker-*

case "${VOICE_MODE:-server}" in
  worker)
    SERVE=("$ROOT/venv/bin/voice-worker")
    ;;
  server)
    # 이 기계 안에서만 듣는다. 밖에서 들어오게 하는 것은 프록시의 일이다.
    SERVE=("$ROOT/venv/bin/voice-serve" --host 127.0.0.1 --port "${VOICE_PORT:-8080}")
    ;;
  *)
    echo "VOICE_MODE 는 server 또는 worker 여야 합니다: ${VOICE_MODE}" >&2
    exit 1
    ;;
esac

# 분석이 도는 동안 맥이 잠들지 않게 한다. 시스템 설정은 바꾸지 않는다.
if command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -i "${SERVE[@]}"
fi
exec "${SERVE[@]}"
