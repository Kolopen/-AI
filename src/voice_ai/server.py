"""분석 API 서버.

보들 Core API 가 녹음을 맡기고 결과를 찾아간다. 앱은 이 서버를 직접 부르지
않는다. 인증·세션·파일 권한은 Core API 가 쥐고 있고, 이 서버는 녹음 하나를
받아 분석만 한다.

분석은 녹음 길이에 따라 수십 초가 걸린다. 요청을 붙잡고 기다리게 하면 중간에
연결이 끊겼을 때 결과를 잃는다. 그래서 접수만 하고 번호를 돌려준 뒤, 부른
쪽이 그 번호로 결과를 찾아가게 한다.

    POST   /v1/analyses          녹음 주소를 주고 접수
    POST   /v1/analyses/upload   녹음 파일을 바로 올려 접수
    GET    /v1/analyses/{id}     상태와 결과
    DELETE /v1/analyses/{id}     결과와 녹음을 지움
    GET    /healthz              서버 상태

진료 녹음과 전사는 건강정보다. 그래서 다음을 지킨다.

- 녹음은 분석이 끝나는 즉시 지운다. 실패해도 지운다.
- 결과는 메모리에만 두고, 정한 시간이 지나면 지운다. 디스크에 쓰지 않는다.
- 로그에는 접수 번호와 걸린 시간만 남긴다. 전사 내용은 남기지 않는다.

GPU 는 하나이므로 한 번에 한 건만 돌린다. 접수 내역이 메모리에 있어서 서버를
여러 대로 늘리면 다른 서버가 접수한 번호를 찾지 못한다. 한 대로 띄운다.
"""

from __future__ import annotations

import argparse
import atexit
import datetime as dt
import hmac
import logging
import os
import queue
import secrets
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from . import terminology
from .pipeline import AnalysisError

logger = logging.getLogger("voice_ai.server")

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"

_CHUNK = 1024 * 1024


class Analyzer(Protocol):
    def describe(self) -> dict: ...

    def run(
        self,
        audio_path: Path,
        *,
        department: str | None = None,
        speakers: int | None = None,
        consult_date: dt.date | None = None,
        questions: dict[str, str] | None = None,
    ) -> dict: ...


@dataclass(frozen=True)
class ServerSettings:
    api_key: str
    # 녹음을 받아 올 수 있는 호스트. 비어 있으면 주소로는 접수하지 않는다.
    # 아무 주소나 받으면 이 서버를 시켜 내부망을 찔러볼 수 있다.
    allowed_audio_hosts: frozenset[str] = frozenset()
    max_audio_bytes: int = 200 * 1024 * 1024
    max_queue: int = 20
    result_ttl_seconds: int = 24 * 3600
    download_timeout_seconds: float = 60.0
    # API 설명 화면(/docs)을 열지. 열쇠 없이 보이는 화면이라 운영에서는 닫아 둔다.
    expose_docs: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ServerSettings:
        env = os.environ if env is None else env
        api_key = env.get("VOICE_API_KEY", "")
        if len(api_key) < 32:
            raise RuntimeError(
                "VOICE_API_KEY 가 없거나 너무 짧습니다(32자 이상). "
                'python3 -c "import secrets; print(secrets.token_urlsafe(48))" 로 만드세요.'
            )
        hosts = frozenset(
            host.strip().lower()
            for host in env.get("VOICE_API_AUDIO_HOSTS", "").split(",")
            if host.strip()
        )
        return cls(
            api_key=api_key,
            allowed_audio_hosts=hosts,
            max_audio_bytes=int(env.get("VOICE_API_MAX_AUDIO_MB", "200")) * 1024 * 1024,
            max_queue=int(env.get("VOICE_API_MAX_QUEUE", "20")),
            result_ttl_seconds=int(env.get("VOICE_API_RESULT_TTL_HOURS", "24")) * 3600,
            expose_docs=env.get("VOICE_API_DOCS", "") == "1",
        )


@dataclass
class Job:
    id: str
    reference: str | None
    params: dict[str, Any]
    audio_url: str | None = None
    audio_path: Path | None = None
    status: str = QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict | None = None
    error: dict | None = None
    deleted: bool = False


class AnalysisRequest(BaseModel):
    audio_url: str = Field(description="녹음을 받아 올 https 주소. 허용된 호스트만 받는다.")
    department: str | None = Field(None, description="진료과. 용어 사전을 고른다.")
    speakers: int | None = Field(None, ge=1, le=6, description="녹음에 나오는 사람 수.")
    consult_date: dt.date | None = Field(None, description="진료일. 비우면 오늘.")
    reference: str | None = Field(
        None, max_length=128, description="부른 쪽이 붙이는 번호. 개인정보를 넣지 않는다."
    )
    questions: dict[str, str] | None = Field(
        None, description="보호자가 미리 남긴 질문. {질문 번호: 질문}"
    )


class JobError(BaseModel):
    code: str
    message: str


class JobView(BaseModel):
    id: str
    status: str
    reference: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: JobError | None = None
    result: dict | None = None


def _iso(stamp: float | None) -> str | None:
    if stamp is None:
        return None
    return dt.datetime.fromtimestamp(stamp, dt.timezone.utc).isoformat(timespec="seconds")


def _view(job: Job) -> JobView:
    return JobView(
        id=job.id,
        status=job.status,
        reference=job.reference,
        created_at=_iso(job.created_at),
        started_at=_iso(job.started_at),
        finished_at=_iso(job.finished_at),
        error=JobError(**job.error) if job.error else None,
        result=job.result,
    )


def _remove(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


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


def create_app(
    analyzer: Analyzer,
    settings: ServerSettings,
    *,
    fetch: Callable[..., None] = download,
) -> FastAPI:
    app = FastAPI(
        title="보들 음성 분석 API",
        version="1.0.0",
        description="진료 녹음을 받아 화자·질문·리포트 초안을 돌려준다.",
        docs_url="/docs" if settings.expose_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.expose_docs else None,
    )
    jobs: dict[str, Job] = {}
    lock = threading.Lock()
    pending: queue.Queue[str] = queue.Queue()
    workspace = Path(tempfile.mkdtemp(prefix="voice-api-"))
    # 서버가 내려갈 때 받아 둔 녹음이 남지 않게 한다. 강제로 죽으면 이 줄이
    # 돌지 않으므로, 임시 폴더는 재시작하면 비는 디스크에 둔다.
    atexit.register(shutil.rmtree, workspace, ignore_errors=True)

    def purge() -> None:
        """보관 시간이 지난 결과를 지운다."""
        cutoff = time.time() - settings.result_ttl_seconds
        with lock:
            expired = [
                job_id
                for job_id, job in jobs.items()
                if job.finished_at is not None and job.finished_at < cutoff
            ]
            for job_id in expired:
                del jobs[job_id]
        if expired:
            logger.info("보관 시간이 지난 결과 %d건을 지웠습니다", len(expired))

    def work() -> None:
        while True:
            try:
                job_id = pending.get(timeout=60)
            except queue.Empty:
                purge()
                continue

            with lock:
                job = jobs.get(job_id)
                if job is None or job.deleted:
                    # 차례가 오기 전에 지운 건이다.
                    _remove(job.audio_path if job else None)
                    jobs.pop(job_id, None)
                    continue
                job.status, job.started_at = RUNNING, time.time()

            try:
                if job.audio_path is None:
                    job.audio_path = workspace / f"{job.id}.audio"
                    fetch(
                        job.audio_url,
                        job.audio_path,
                        max_bytes=settings.max_audio_bytes,
                        timeout=settings.download_timeout_seconds,
                    )
                result = analyzer.run(job.audio_path, **job.params)
                outcome: tuple[str, dict | None, dict | None] = (DONE, result, None)
            except AnalysisError as error:
                outcome = (FAILED, None, {"code": error.code, "message": error.message})
            except Exception as error:  # noqa: BLE001 - 한 건이 깨져도 서버는 살아야 한다
                # 예외 글에 전사가 섞여 있을 수 있어 종류만 남긴다.
                logger.error("분석 %s 가 깨졌습니다: %s", job.id, type(error).__name__)
                outcome = (
                    FAILED,
                    None,
                    {"code": "internal_error", "message": "분석 중 오류가 났습니다."},
                )
            finally:
                _remove(job.audio_path)

            with lock:
                job.finished_at = time.time()
                if job.deleted:
                    # 도는 사이에 지워 달라고 했다. 결과를 남기지 않는다.
                    jobs.pop(job_id, None)
                    continue
                job.status, job.result, job.error = outcome
            logger.info(
                "분석 %s %s (%.1f초)", job.id, job.status, job.finished_at - job.started_at
            )
            purge()

    threading.Thread(target=work, name="voice-analysis", daemon=True).start()

    def authorize(request: Request) -> None:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.strip().encode(), settings.api_key.encode()
        ):
            raise HTTPException(
                401, "인증 정보가 없거나 틀립니다.", headers={"WWW-Authenticate": "Bearer"}
            )

    def check_department(department: str | None) -> None:
        if department and department not in terminology.available():
            raise HTTPException(
                422, f"'{department}' 사전이 없습니다. 있는 것: {', '.join(terminology.available())}"
            )

    def enqueue(job: Job, response: Response) -> JobView:
        with lock:
            waiting = sum(1 for other in jobs.values() if other.status in (QUEUED, RUNNING))
            if waiting >= settings.max_queue:
                _remove(job.audio_path)
                raise HTTPException(
                    429, "밀린 분석이 많습니다. 잠시 뒤에 다시 보내세요.", headers={"Retry-After": "60"}
                )
            jobs[job.id] = job
        pending.put(job.id)
        logger.info("분석 %s 접수", job.id)
        response.headers["Location"] = f"/v1/analyses/{job.id}"
        return _view(job)

    @app.get("/healthz", summary="서버 상태")
    def health() -> dict:
        with lock:
            queued = sum(1 for job in jobs.values() if job.status == QUEUED)
            running = any(job.status == RUNNING for job in jobs.values())
        return {"status": "ok", "queued": queued, "running": running, **analyzer.describe()}

    @app.post(
        "/v1/analyses",
        status_code=202,
        response_model=JobView,
        response_model_exclude_none=True,
        dependencies=[Depends(authorize)],
        summary="녹음 주소로 분석 접수",
    )
    def submit(body: AnalysisRequest, response: Response) -> JobView:
        check_department(body.department)
        try:
            check_audio_url(body.audio_url, settings.allowed_audio_hosts)
        except ValueError as error:
            raise HTTPException(422, f"audio_url: {error}") from error
        job = Job(
            id=secrets.token_urlsafe(16),
            reference=body.reference,
            audio_url=body.audio_url,
            params={
                "department": body.department,
                "speakers": body.speakers,
                "consult_date": body.consult_date,
                "questions": body.questions,
            },
        )
        return enqueue(job, response)

    @app.post(
        "/v1/analyses/upload",
        status_code=202,
        response_model=JobView,
        response_model_exclude_none=True,
        dependencies=[Depends(authorize)],
        summary="녹음 파일을 올려 분석 접수",
    )
    async def upload(
        request: Request,
        response: Response,
        department: str | None = None,
        speakers: int | None = Query(None, ge=1, le=6),
        consult_date: dt.date | None = None,
        reference: str | None = Query(None, max_length=128),
    ) -> JobView:
        """요청 본문이 곧 녹음 파일이다(m4a, wav, mp3 등). 폼으로 싸지 않는다."""
        check_department(department)
        job_id = secrets.token_urlsafe(16)
        path = workspace / f"{job_id}.audio"
        total = 0
        try:
            with path.open("wb") as out:
                async for block in request.stream():
                    total += len(block)
                    if total > settings.max_audio_bytes:
                        raise HTTPException(413, "녹음 파일이 너무 큽니다.")
                    out.write(block)
            if total == 0:
                raise HTTPException(422, "본문이 비어 있습니다. 녹음 파일을 본문에 실어 보내세요.")
        except BaseException:
            _remove(path)
            raise
        job = Job(
            id=job_id,
            reference=reference,
            audio_path=path,
            params={
                "department": department,
                "speakers": speakers,
                "consult_date": consult_date,
                "questions": None,
            },
        )
        return enqueue(job, response)

    @app.get(
        "/v1/analyses/{job_id}",
        response_model=JobView,
        response_model_exclude_none=True,
        dependencies=[Depends(authorize)],
        summary="상태와 결과",
    )
    def read(job_id: str) -> JobView:
        purge()
        with lock:
            job = jobs.get(job_id)
            if job is None or job.deleted:
                raise HTTPException(404, "그런 접수 번호가 없습니다. 지웠거나 보관 시간이 지났습니다.")
            return _view(job)

    @app.delete(
        "/v1/analyses/{job_id}",
        status_code=204,
        dependencies=[Depends(authorize)],
        summary="결과와 녹음을 지움",
    )
    def delete(job_id: str) -> Response:
        with lock:
            job = jobs.get(job_id)
            if job is None or job.deleted:
                raise HTTPException(404, "그런 접수 번호가 없습니다. 지웠거나 보관 시간이 지났습니다.")
            if job.status in (QUEUED, RUNNING):
                # 일꾼이 쥐고 있다. 표시만 해 두면 일꾼이 녹음을 지우고 결과를 버린다.
                job.deleted = True
                job.result = None
            else:
                del jobs[job_id]
        logger.info("분석 %s 삭제", job_id)
        return Response(status_code=204)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="보들 음성 분석 API 서버")
    parser.add_argument("--host", default="127.0.0.1", help="듣는 주소 (기본 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)

    import uvicorn

    from .pipeline import Pipeline, Settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # 전사 엔진의 진행 로그는 남기지 않는다. 수준을 낮추면 인식한 글이 찍힌다.
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    try:
        server_settings = ServerSettings.from_env()
        pipeline_settings = Settings.from_env()
    except RuntimeError as error:
        parser.error(str(error))

    logger.info("모델을 올리는 중입니다")
    app = create_app(Pipeline(pipeline_settings), server_settings)
    # 접수 내역이 메모리에 있다. 일꾼을 늘리면 서로의 접수를 보지 못한다.
    uvicorn.run(app, host=args.host, port=args.port, workers=1, server_header=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
