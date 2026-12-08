#!/bin/bash
# 분석 서버를 맥에 자동 실행으로 등록한다(로그인하면 뜨고, 죽으면 다시 뜬다).
#
#   service.sh install     등록하고 띄운다
#   service.sh restart     설정(env)을 고친 뒤 다시 띄운다
#   service.sh status      떠 있는지 본다
#   service.sh logs        로그를 본다
#   service.sh uninstall   내리고 등록을 지운다
#
# 관리자 권한을 쓰지 않는다. 로그인한 사용자 몫으로 등록하므로, 맥이 재부팅되면
# 로그인해야 뜬다(시스템 설정에서 자동 로그인을 켜 두면 사람 손이 필요 없다).
set -eu

ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
LABEL=kr.bodeul.voice
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
RUN="$(cd "$(dirname "$0")" && pwd)/run.sh"
LOG="$ROOT/logs/server.log"

write_plist() {
  mkdir -p "$(dirname "$PLIST")" "$ROOT/logs"
  cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$RUN</string></array>
  <key>EnvironmentVariables</key>
  <dict><key>BODEUL_VOICE_HOME</key><string>$ROOT</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PLIST
}

port() { (set -a; . "$ROOT/env"; set +a; echo "${VOICE_PORT:-8080}"); }
mode() { (set -a; . "$ROOT/env"; set +a; echo "${VOICE_MODE:-server}"); }

wait_up() {
  echo "모델을 올리는 중입니다..."
  if [ "$(mode)" = worker ]; then
    # 작업기는 듣는 포트가 없다. 로그에 시작했다는 줄이 새로 찍히는지 본다.
    before=${1:-0}
    for _ in $(seq 1 90); do
      now=$(grep -c "작업기 시작" "$LOG" 2>/dev/null || true)
      if [ "${now:-0}" -gt "$before" ]; then
        echo "작업기가 떴습니다."
        tail -n 1 "$LOG"
        return 0
      fi
      sleep 2
    done
    echo "3분이 지나도 뜨지 않았습니다. 로그를 보세요: $LOG" >&2
    tail -n 20 "$LOG" >&2 || true
    return 1
  fi
  for _ in $(seq 1 90); do
    if curl -fsS -m 2 "http://127.0.0.1:$(port)/healthz" >/dev/null 2>&1; then
      echo "떴습니다: http://127.0.0.1:$(port)"
      return 0
    fi
    sleep 2
  done
  echo "3분이 지나도 뜨지 않았습니다. 로그를 보세요: $LOG" >&2
  tail -n 20 "$LOG" >&2 || true
  return 1
}

case "${1:-}" in
  install)
    [ -f "$ROOT/env" ] || { echo "setup.sh 를 먼저 돌리세요." >&2; exit 1; }
    write_plist
    started=$(grep -c "작업기 시작" "$LOG" 2>/dev/null || true)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    wait_up "${started:-0}"
    ;;
  restart)
    started=$(grep -c "작업기 시작" "$LOG" 2>/dev/null || true)
    launchctl kickstart -k "$DOMAIN/$LABEL"
    wait_up "${started:-0}"
    ;;
  status)
    if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
      launchctl print "$DOMAIN/$LABEL" | grep -E "state =|pid =|last exit code" || true
    else
      echo "등록되어 있지 않습니다."
    fi
    if [ "$(mode)" = worker ]; then
      echo "작업기 모드입니다. 최근 로그:"
      tail -n 5 "$LOG" 2>/dev/null || true
    else
      curl -fsS -m 2 "http://127.0.0.1:$(port)/healthz" && echo || echo "서버가 응답하지 않습니다."
    fi
    ;;
  logs)
    tail -n "${2:-50}" "$LOG"
    ;;
  uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "내렸습니다. 폴더($ROOT)는 그대로 있습니다."
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 2
    ;;
esac
