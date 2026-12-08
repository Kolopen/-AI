"""녹음을 주소에서 받아 온다. 분석 서버와 작업기가 같이 쓴다.

받아 오는 쪽이 주소를 그대로 믿으면, 주소를 주는 쪽이 이 기계에서만 닿는 곳
(내부망, 클라우드 메타데이터)을 대신 읽게 시킬 수 있다. 그래서 https 와 허용한
호스트만 받고, 다른 곳으로 넘기는 응답은 따라가지 않는다.
"""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .pipeline import AnalysisError

_CHUNK = 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """다른 주소로 넘기는 응답은 따라가지 않는다. 허용 목록을 비켜 가는 길이다."""

    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


def check_audio_url(url: str, allowed_hosts: frozenset[str]) -> None:
    """받아 와도 되는 주소인지 본다. 아니면 ValueError."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise ValueError("https 주소만 받습니다.")
    if (parts.hostname or "").lower() not in allowed_hosts:
        raise ValueError("허용되지 않은 호스트입니다.")
    if parts.username or parts.password:
        raise ValueError("주소에 계정 정보를 넣을 수 없습니다.")


def download(url: str, target: Path, *, max_bytes: int, timeout: float) -> None:
    """녹음을 받아 파일에 쓴다. 정한 크기를 넘으면 멈춘다."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(url, timeout=timeout) as response, target.open("wb") as out:
            total = 0
            while block := response.read(_CHUNK):
                total += len(block)
                if total > max_bytes:
                    raise AnalysisError("audio_too_large", "녹음 파일이 너무 큽니다.")
                out.write(block)
    except AnalysisError:
        raise
    except (urllib.error.URLError, OSError) as error:
        raise AnalysisError("audio_download_failed", "녹음을 받아 오지 못했습니다.") from error
