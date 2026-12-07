#!/usr/bin/env bash
# 올린 서버가 제대로 잠겨 있는지 밖에서 확인한다.
#
#   VOICE_API_KEY=... ./deploy/check.sh voice.example.com
#
# 허용 목록에 있는 곳(보들 서버나 내 PC)에서 돌린다. 허용되지 않은 곳에서
# 돌리면 첫 줄부터 403 이 나오는데, 그것도 확인이다("밖에서는 막힌다").

set -uo pipefail

if [ $# -lt 1 ]; then
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

HOST="$1"
BASE="https://$HOST"
failed=0

check() {  # check "설명" 기대값 실제값
    if [ "$2" = "$3" ]; then
        printf '  통과  %s (%s)\n' "$1" "$3"
    else
        printf '  실패  %s: %s 이어야 하는데 %s\n' "$1" "$2" "$3"
        failed=1
    fi
}

code() { curl -s -o /dev/null -m 20 -w '%{http_code}' "$@"; }

echo "[1] HTTPS"
check "인증서가 유효하다" 200 "$(code "$BASE/healthz")"
check "http 로 오면 https 로 넘긴다" 308 "$(code "http://$HOST/healthz")"
check "옛 TLS(1.1)는 받지 않는다" 000 "$(code --tls-max 1.1 "$BASE/healthz")"
hsts="$(curl -s -m 20 -D - -o /dev/null "$BASE/healthz" | grep -ci '^strict-transport-security')"
check "https 로만 오라는 머리글이 있다" 1 "$hsts"

echo "[2] 열쇠"
check "열쇠 없이는 접수하지 못한다" 401 "$(code -X POST --data-binary x "$BASE/v1/analyses/upload")"
check "틀린 열쇠도 안 된다" 401 "$(code -H 'Authorization: Bearer wrong' "$BASE/v1/analyses/x")"
if [ -n "${VOICE_API_KEY:-}" ]; then
    check "맞는 열쇠는 통한다(없는 번호라 404)" 404 \
        "$(code -H "Authorization: Bearer $VOICE_API_KEY" "$BASE/v1/analyses/none")"
else
    echo "  건너뜀  VOICE_API_KEY 를 주면 맞는 열쇠도 확인한다"
fi

echo "[3] 닫아 둔 것"
check "API 설명 화면이 닫혀 있다" 404 "$(code "$BASE/docs")"
check "분석 서버 포트(8080)가 밖에서 안 보인다" 000 "$(code -m 5 "http://$HOST:8080/healthz")"

echo
if [ "$failed" -eq 0 ]; then
    echo "모두 통과했습니다."
    echo "허용 목록에 없는 곳(휴대폰 테더링 등)에서 한 번 더 돌려, 전부 403 으로 막히는지도 보세요."
else
    echo "실패한 항목이 있습니다."
fi
exit "$failed"
