#!/usr/bin/env bash
# 서버 방화벽을 건다. 한 번만 돌리면 된다.
#
#   sudo ADMIN_IP=198.51.100.7 ./deploy/firewall.sh
#
# 여는 것은 셋뿐이다.
#   22   관리자 IP 에서만 (SSH)
#   80   인증서 발급 확인과 https 로 넘기기
#   443  API. 누가 들어올 수 있는지는 프록시(Caddyfile)가 IP 로 가른다
#
# 80, 443 을 방화벽에서 보들 서버 IP 로만 좁히지 않는 까닭: 그러면 인증서를
# 내주는 쪽이 이 서버를 확인하지 못해 인증서가 나오지 않는다. 그리고 Docker 가
# 내는 포트는 ufw 규칙을 거치지 않는다. 그래서 IP 제한은 프록시가 맡는다.

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "sudo 로 돌려 주세요." >&2
    exit 1
fi
if [ -z "${ADMIN_IP:-}" ]; then
    echo "ADMIN_IP 가 없습니다. SSH 로 들어올 내 공인 IP 를 주세요." >&2
    echo "  sudo ADMIN_IP=198.51.100.7 $0" >&2
    exit 1
fi
if ! command -v ufw >/dev/null; then
    apt-get update && apt-get install -y ufw
fi

ufw --force reset
ufw default deny incoming
ufw default allow outgoing
for ip in $ADMIN_IP; do
    ufw allow from "$ip" to any port 22 proto tcp comment 'SSH (관리자)'
done
ufw allow 80/tcp comment '인증서 발급, https 로 넘기기'
ufw allow 443/tcp comment 'API (IP 제한은 프록시가 한다)'
ufw --force enable
ufw status verbose
