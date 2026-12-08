"""보들 서버에서 일감을 가져와 분석하고 결과를 올리는 작업기.

분석 서버(`voice_ai.server`)와 하는 일은 같고 방향만 반대다. 분석 서버는 밖에서
들어오는 요청을 기다리고, 작업기는 스스로 밖으로 나가 일감을 묻는다. 밖에서
이 기계로 들어오는 길이 없어도 되므로 집 공유기 뒤에서도 돈다.

    일감 가져가기  POST {base}/api/internal/voice-analysis/jobs/claim
    결과 올리기    POST {base}/api/internal/voice-analysis/jobs/{id}/result
    실패 알리기    POST {base}/api/internal/voice-analysis/jobs/{id}/failure

주고받는 모양은 docs/worker-contract.md 에 있다.

- 대기열과 결과는 보들 서버가 갖는다. 작업기는 아무것도 보관하지 않는다.
  작업기가 죽으면 보들 서버가 시간이 지난 일감을 다시 내준다.
- 녹음은 분석이 끝나는 즉시 지운다. 로그에 대화 내용을 남기지 않는다.
- 한 번에 한 건만 돈다. GPU 한 장(또는 CPU)에 모델 한 벌이다.
"""

from __future__ import annotations

import argparse
import atexit
import datetime as dt
import json
import logging
import os
import shutil
import signal
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from . import terminology
from .fetch import check_audio_url, download
from .pipeline import AnalysisError

logger = logging.getLogger("voice_ai.worker")

API_PREFIX = "/api/internal/voice-analysis/jobs"
MIN_KEY_LENGTH = 32
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# 결과를 못 올렸을 때 다시 해 보는 간격(초). 다 쓰면 그 결과는 버린다.
# 보들 서버가 시간이 지난 일감을 다시 내주므로 잃는 것은 계산한 시간뿐이다.
RESULT_RETRY_DELAYS = (2, 5, 15, 30, 60)

# 일감을 묻다가 실패하면 쉬는 시간을 늘린다. 보들 서버가 내려가 있는 동안
# 몇 초마다 두드리지 않게 한다.
MAX_BACKOFF_SECONDS = 60


class Analyzer(Protocol):
    def run(
        self,
        audio_path: Path,
        *,
        department: str | None = None,
        speakers: int | None = None,
        consult_date: dt.date | None = None,
        questions: dict[str, str] | None = None,
    ) -> dict: ...


class Rejected(Exception):
    """보들 서버가 요청을 거절했다(4xx). 다시 보내도 같은 답이 온다."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class Unreachable(Exception):
    """보들 서버에 닿지 못했거나 서버 쪽 오류(5xx)다. 잠시 뒤에 다시 해 볼 만하다."""


def _is_local(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "").lower() in LOCAL_HOSTS


def check_base_url(url: str, *, allow_local_http: bool) -> None:
    """보들 서버 주소가 쓸 만한지 본다. 아니면 ValueError."""
    parts = urllib.parse.urlsplit(url)
    if parts.username or parts.password:
        raise ValueError("주소에 계정 정보를 넣을 수 없습니다.")
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and allow_local_http and _is_local(url):
        return
    raise ValueError("보들 서버 주소는 https 여야 합니다.")


@dataclass(frozen=True)
class WorkerSettings:
    base_url: str
    key: str
    allowed_audio_hosts: frozenset[str] = frozenset()
    max_audio_bytes: int = 200 * 1024 * 1024
    poll_seconds: float = 10.0
    download_timeout_seconds: float = 60.0
    request_timeout_seconds: float = 30.0
    # 이 기계 안의 가짜 보들 서버로 시험할 때만 켠다. 켜도 127.0.0.1 밖의 http 는 받지 않는다.
    allow_local_http: bool = False
    worker_id: str = ""

    def __post_init__(self) -> None:
        if len(self.key) < MIN_KEY_LENGTH:
            raise ValueError(f"작업기 열쇠는 {MIN_KEY_LENGTH}자 이상이어야 합니다.")
        check_base_url(self.base_url, allow_local_http=self.allow_local_http)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WorkerSettings:
        env = os.environ if env is None else env
        missing = [name for name in ("VOICE_WORKER_URL", "VOICE_WORKER_KEY") if not env.get(name)]
        if missing:
            raise RuntimeError(f"환경 변수가 없습니다: {', '.join(missing)}")
        hosts = frozenset(
            host.strip().lower()
            for host in env.get("VOICE_API_AUDIO_HOSTS", "").split(",")
            if host.strip()
        )
        return cls(
            base_url=env["VOICE_WORKER_URL"].rstrip("/"),
            key=env["VOICE_WORKER_KEY"],
            allowed_audio_hosts=hosts,
            max_audio_bytes=int(env.get("VOICE_API_MAX_AUDIO_MB", "200")) * 1024 * 1024,
            poll_seconds=float(env.get("VOICE_WORKER_POLL_SECONDS", "10")),
            allow_local_http=env.get("VOICE_WORKER_ALLOW_LOCAL_HTTP") == "1",
            worker_id=env.get("VOICE_WORKER_ID") or socket.gethostname(),
        )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """다른 주소로 넘기는 응답은 따라가지 않는다. 열쇠가 엉뚱한 곳으로 가는 길이다."""

    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


class Client:
    """보들 서버의 창구 세 개를 부른다."""

    def __init__(self, settings: WorkerSettings) -> None:
        self._settings = settings
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _post(self, path: str, body: dict) -> tuple[int, bytes]:
        request = urllib.request.Request(
            self._settings.base_url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._settings.key}",
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
        )
        try:
            with self._opener.open(request, timeout=self._settings.request_timeout_seconds) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            if 400 <= error.code < 500:
                raise Rejected(error.code) from None
            raise Unreachable(f"HTTP {error.code}") from None
        except (urllib.error.URLError, OSError) as error:
            raise Unreachable(type(error).__name__) from None

    def claim(self) -> dict | None:
        """일감 하나를 가져온다. 없으면 None."""
        status, body = self._post(f"{API_PREFIX}/claim", {"worker_id": self._settings.worker_id})
        if status == 204 or not body:
            return None
        try:
            job = json.loads(body)
        except ValueError:
            raise Unreachable("일감 응답을 읽을 수 없습니다") from None
        return job if isinstance(job, dict) else None

    def submit_result(self, job_id: str, attempt: int, result: dict) -> None:
        self._post(f"{API_PREFIX}/{urllib.parse.quote(job_id, safe='')}/result",
                   {"attempt": attempt, "result": result})

    def submit_failure(self, job_id: str, attempt: int, *, code: str, message: str, retryable: bool) -> None:
        self._post(
            f"{API_PREFIX}/{urllib.parse.quote(job_id, safe='')}/failure",
            {"attempt": attempt, "code": code, "message": message, "retryable": retryable},
        )


class BadJob(Exception):
    """보들 서버가 준 일감을 그대로는 돌릴 수 없다."""


def _parse_job(job: dict) -> dict[str, Any]:
    """일감에서 분석에 넘길 값을 꺼낸다. 모양이 틀리면 BadJob."""
    audio_url = job.get("audio_url")
    if not isinstance(audio_url, str) or not audio_url:
        raise BadJob("audio_url 이 없습니다.")

    speakers = job.get("speakers")
    if speakers is not None and (isinstance(speakers, bool) or not isinstance(speakers, int) or not 1 <= speakers <= 6):
        raise BadJob("speakers 는 1~6 사이의 정수여야 합니다.")

    department = job.get("department")
    if department is not None and not isinstance(department, str):
        raise BadJob("department 는 글자여야 합니다.")

    consult_date = job.get("consult_date")
    if consult_date is not None:
        try:
            consult_date = dt.date.fromisoformat(consult_date)
        except (TypeError, ValueError):
            raise BadJob("consult_date 는 YYYY-MM-DD 여야 합니다.") from None

    questions = job.get("questions")
    if questions is not None and not (
        isinstance(questions, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in questions.items())
    ):
        raise BadJob("questions 는 {번호: 질문} 이어야 합니다.")

    return {
        "audio_url": audio_url,
        "department": department or None,
        "speakers": speakers,
        "consult_date": consult_date,
        "questions": questions or None,
    }


class Worker:
    def __init__(
        self,
        analyzer: Analyzer,
        settings: WorkerSettings,
        *,
        client: Client | None = None,
        fetch: Callable[..., None] = download,
        sleep: Callable[[float], Any] | None = None,
        retry_delays: tuple[float, ...] = RESULT_RETRY_DELAYS,
    ) -> None:
        self._analyzer = analyzer
        self._settings = settings
        self._client = client or Client(settings)
        self._fetch = fetch
        self._stop = threading.Event()
        self._sleep = sleep or self._stop.wait
        self._retry_delays = retry_delays
        self._workspace = Path(tempfile.mkdtemp(prefix="voice-worker-"))
        # 작업기가 내려갈 때 받아 둔 녹음이 남지 않게 한다. 강제로 죽으면 이 줄이 돌지
        # 않으므로, 임시 폴더는 다시 띄울 때 비우는 자리에 둔다(deploy/macos/run.sh).
        atexit.register(shutil.rmtree, self._workspace, ignore_errors=True)

    def stop(self) -> None:
        """하던 일감까지만 끝내고 멈춘다."""
        self._stop.set()

    def close(self) -> None:
        shutil.rmtree(self._workspace, ignore_errors=True)

    def _check_audio_url(self, url: str) -> None:
        if self._settings.allow_local_http and _is_local(url):
            if urllib.parse.urlsplit(url).scheme in ("http", "https"):
                return
        check_audio_url(url, self._settings.allowed_audio_hosts)

    def run_once(self) -> bool:
        """일감을 하나 가져와 처리한다. 가져온 것이 없으면 False.

        보들 서버에 닿지 못하면 Unreachable, 거절당하면 Rejected 가 올라간다.
        """
        job = self._client.claim()
        if job is None:
            return False

        job_id, attempt = job.get("job_id"), job.get("attempt")
        if not isinstance(job_id, str) or not job_id or isinstance(attempt, bool) or not isinstance(attempt, int):
            # 어느 일감인지 몰라 실패를 알릴 수도 없다. 보들 서버가 시간이 지나면 다시 내준다.
            logger.error("일감에 job_id 나 attempt 가 없습니다. 건너뜁니다.")
            return True

        started = time.monotonic()
        audio_path = self._workspace / f"{attempt}-{os.urandom(8).hex()}.audio"
        try:
            params = _parse_job(job)
            try:
                self._check_audio_url(params["audio_url"])
            except ValueError as error:
                raise BadJob(str(error)) from None
            self._fetch(
                params["audio_url"],
                audio_path,
                max_bytes=self._settings.max_audio_bytes,
                timeout=self._settings.download_timeout_seconds,
            )
            requested = params["department"]
            # 예약에 적힌 진료과 이름은 사람마다 다르게 적는다. 맞는 사전이 없다고 초안을 못 만들면
            # 안 되므로 공통 사전으로 돌린다. 과 이름은 로그에 남기지 않는다.
            department = terminology.resolve(requested)
            if requested and department is None:
                logger.info("일감 %s: 사전이 없는 진료과라 공통 사전으로 돌립니다.", job_id)
            result = self._analyzer.run(
                audio_path,
                department=department,
                speakers=params["speakers"],
                consult_date=params["consult_date"],
                questions=params["questions"],
            )
        except BadJob as error:
            logger.warning("일감 %s 을 돌릴 수 없습니다: %s", job_id, error)
            self._report_failure(job_id, attempt, code="bad_job", message=str(error), retryable=False)
            return True
        except AnalysisError as error:
            logger.info("일감 %s 실패: %s", job_id, error.code)
            self._report_failure(
                job_id,
                attempt,
                code=error.code,
                message=error.message,
                # 받아 오다 끊긴 것은 다시 하면 될 수 있다. 나머지는 같은 녹음이면 같은 결과다.
                retryable=error.code == "audio_download_failed",
            )
            return True
        except Exception as error:  # noqa: BLE001 - 한 건이 죽어도 작업기는 살아 있어야 한다
            # 오류 글에 대화 내용이 섞일 수 있으므로 종류만 남긴다.
            logger.error("일감 %s 에서 뜻밖의 오류: %s", job_id, type(error).__name__)
            self._report_failure(
                job_id, attempt, code="internal_error", message="분석 중 오류가 났습니다.", retryable=True
            )
            return True
        finally:
            audio_path.unlink(missing_ok=True)

        # 예약에 적힌 진료과를 그대로 결과에 남긴다. 어느 과 녹음이 얼마나 들어오는지, 어느 과 사전이
        # 모자란지를 나중에 셀 수 있게 한다. meta.department 는 실제로 쓴 사전이다.
        result = {**result, "meta": {**result.get("meta", {}), "department_requested": requested}}
        self._report_result(job_id, attempt, result)
        logger.info("일감 %s 완료 (%.1f초)", job_id, time.monotonic() - started)
        return True

    def _deliver(self, what: str, job_id: str, send: Callable[[], None]) -> bool:
        """결과나 실패를 올린다. 닿지 않으면 간격을 두고 다시 해 본다."""
        for delay in (*self._retry_delays, None):
            try:
                send()
                return True
            except Rejected as error:
                if error.status == 409:
                    # 기한이 지나 다른 작업기에 넘어갔거나 이미 끝난 일감이다.
                    logger.warning("일감 %s 의 %s 를 보들 서버가 받지 않았습니다(이미 넘어간 일감).", job_id, what)
                else:
                    logger.error("일감 %s 의 %s 를 보들 서버가 거절했습니다: HTTP %s", job_id, what, error.status)
                return False
            except Unreachable as error:
                if delay is None or self._stop.is_set():
                    logger.error("일감 %s 의 %s 를 올리지 못하고 버립니다: %s", job_id, what, error)
                    return False
                logger.warning("일감 %s 의 %s 를 올리지 못했습니다(%s). %s초 뒤 다시 합니다.", job_id, what, error, delay)
                self._sleep(delay)
        return False

    def _report_result(self, job_id: str, attempt: int, result: dict) -> None:
        self._deliver("결과", job_id, lambda: self._client.submit_result(job_id, attempt, result))

    def _report_failure(self, job_id: str, attempt: int, *, code: str, message: str, retryable: bool) -> None:
        self._deliver(
            "실패 알림",
            job_id,
            lambda: self._client.submit_failure(job_id, attempt, code=code, message=message, retryable=retryable),
        )

    def run_forever(self) -> None:
        backoff = 0.0
        while not self._stop.is_set():
            try:
                worked = self.run_once()
            except Rejected as error:
                # 열쇠가 틀렸거나 주소가 틀렸다. 사람이 고쳐야 하므로 크게 알리고 천천히 다시 본다.
                backoff = MAX_BACKOFF_SECONDS
                logger.error("보들 서버가 일감 요청을 거절했습니다: HTTP %s. 열쇠와 주소를 확인하세요.", error.status)
            except Unreachable as error:
                backoff = min(max(backoff * 2, self._settings.poll_seconds), MAX_BACKOFF_SECONDS)
                logger.warning("보들 서버에 닿지 못했습니다(%s). %.0f초 뒤 다시 합니다.", error, backoff)
            else:
                if backoff:
                    logger.info("보들 서버에 다시 닿았습니다.")
                backoff = 0.0
                if worked:
                    continue  # 밀린 일감이 있을 수 있으니 쉬지 않고 바로 묻는다
            self._sleep(backoff or self._settings.poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="보들 서버에서 일감을 가져와 분석하는 작업기")
    parser.add_argument("--once", action="store_true", help="일감을 하나만 처리하고 끝낸다(없으면 그냥 끝낸다)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    from .pipeline import Pipeline, Settings

    settings = WorkerSettings.from_env()
    if settings.allow_local_http:
        logger.warning("시험 모드입니다: 이 기계 안의 http 주소를 받습니다. 운영에서는 끄세요.")
    pipeline = Pipeline(Settings.from_env())
    worker = Worker(pipeline, settings)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: worker.stop())

    host = urllib.parse.urlsplit(settings.base_url).netloc
    logger.info("작업기 시작: %s 에서 일감을 가져옵니다. 모델 %s", host, pipeline.describe()["engine"])
    try:
        if args.once:
            worker.run_once()
        else:
            worker.run_forever()
    finally:
        worker.close()
    logger.info("작업기를 멈췄습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
