"""시험용 가짜 보들 서버. 운영에 쓰지 않는다.

진짜 보들 서버에 창구가 생기기 전에 작업기를 끝까지 돌려 보려고 만든 것이다.
docs/worker-contract.md 의 약속을 그대로 따르므로, 진짜 창구를 만들 때 어떻게
움직여야 하는지 보는 본보기로도 쓴다.

- 이 기계 안(127.0.0.1)에서만 듣는다. 열쇠 검사는 진짜처럼 한다.
- 일감과 결과는 메모리에만 있다. 끄면 사라진다.
- 녹음은 이 기계의 파일을 그대로 내준다.
- 화면에 찍는 요약에는 대화 내용을 넣지 않는다. 역할과 글자 수만 낸다.

    voice-fake-bodeul --audio 녹음1.m4a --audio 녹음2.m4a --speakers 2 --exit-when-done
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .worker import API_PREFIX, MIN_KEY_LENGTH

logger = logging.getLogger("voice_ai.fake_bodeul")

QUEUED, PROCESSING, DONE, FAILED = "QUEUED", "PROCESSING", "DONE", "FAILED"

# 결과에 꼭 있어야 하는 칸. 진짜 보들 서버도 이 정도는 보고 받아야 한다.
REQUIRED_RESULT_KEYS = ("report_draft", "speakers", "transcript", "meta")


@dataclass
class FakeJob:
    id: str
    audio_path: Path
    department: str | None = None
    speakers: int | None = None
    consult_date: str | None = None
    questions: dict[str, str] | None = None
    state: str = QUEUED
    attempt: int = 0
    lease_expires_at: float = 0.0
    audio_token: str = ""
    created_at: float = 0.0
    claimed_at: float | None = None
    finished_at: float | None = None
    result: dict | None = None
    error: dict | None = None
    history: list[str] = field(default_factory=list)


class Board:
    """일감판. 진짜 보들 서버에서는 DB 표 하나가 이 일을 한다."""

    def __init__(self, *, lease_seconds: float, max_attempts: int, clock: Callable[[], float]) -> None:
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self._clock = clock
        self._lock = threading.Lock()
        self.jobs: dict[str, FakeJob] = {}

    def add(self, audio_path: Path, **params: Any) -> FakeJob:
        job = FakeJob(id=secrets.token_hex(8), audio_path=Path(audio_path), created_at=self._clock(), **params)
        with self._lock:
            self.jobs[job.id] = job
        logger.info("일감 %s: 대기 (%s)", job.id, job.audio_path.name)
        return job

    def _expire(self) -> None:
        """기한이 지난 일감을 되돌린다. 작업기가 죽었거나 너무 오래 걸린 것이다."""
        now = self._clock()
        for job in self.jobs.values():
            if job.state == PROCESSING and job.lease_expires_at <= now:
                job.history.append(f"{job.attempt}번째 기한 지남")
                self._retry_or_fail(job, {"code": "lease_expired", "message": "기한 안에 끝나지 않았습니다."})

    def _retry_or_fail(self, job: FakeJob, error: dict) -> None:
        job.audio_token = ""
        if job.attempt < self.max_attempts:
            job.state = QUEUED
            logger.info("일감 %s: 다시 대기 (%s)", job.id, error["code"])
        else:
            job.state, job.error, job.finished_at = FAILED, error, self._clock()
            logger.info("일감 %s: 실패 (%s)", job.id, error["code"])

    def claim(self) -> FakeJob | None:
        with self._lock:
            self._expire()
            waiting = sorted((j for j in self.jobs.values() if j.state == QUEUED), key=lambda j: j.created_at)
            if not waiting:
                return None
            job = waiting[0]
            job.state = PROCESSING
            job.attempt += 1
            job.claimed_at = self._clock()
            job.lease_expires_at = job.claimed_at + self.lease_seconds
            # 녹음 주소는 가져갈 때마다 새로 만든다. 지난번 주소는 죽는다.
            job.audio_token = secrets.token_urlsafe(24)
            logger.info("일감 %s: 처리 중 (%d번째)", job.id, job.attempt)
            return job

    def _owned(self, job_id: str, attempt: int) -> FakeJob:
        self._expire()
        job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "그런 일감이 없습니다.")
        if job.state != PROCESSING or job.attempt != attempt:
            # 기한이 지나 다시 대기로 갔거나, 다른 작업기가 가져갔거나, 이미 끝났다.
            raise HTTPException(409, "이 일감은 더 이상 이 작업기의 것이 아닙니다.")
        return job

    def complete(self, job_id: str, attempt: int, result: dict) -> None:
        with self._lock:
            job = self._owned(job_id, attempt)
            missing = [key for key in REQUIRED_RESULT_KEYS if key not in result]
            if missing:
                raise HTTPException(422, f"결과에 빠진 칸이 있습니다: {', '.join(missing)}")
            job.state, job.result, job.finished_at, job.audio_token = DONE, result, self._clock(), ""
            logger.info("일감 %s: 완료 (%.0f초)", job.id, job.finished_at - (job.claimed_at or job.finished_at))

    def fail(self, job_id: str, attempt: int, error: dict, *, retryable: bool) -> None:
        with self._lock:
            job = self._owned(job_id, attempt)
            job.history.append(f"{attempt}번째 실패: {error['code']}")
            if retryable:
                self._retry_or_fail(job, error)
            else:
                job.state, job.error, job.finished_at, job.audio_token = FAILED, error, self._clock(), ""
                logger.info("일감 %s: 실패 (%s)", job.id, error["code"])

    def audio_for(self, job_id: str, token: str) -> Path:
        with self._lock:
            self._expire()
            job = self.jobs.get(job_id)
            if (
                job is None
                or job.state != PROCESSING
                or not job.audio_token
                or not hmac.compare_digest(job.audio_token, token)
            ):
                raise HTTPException(404, "없는 주소입니다.")
            return job.audio_path

    def overview(self) -> list[dict]:
        """일감마다 한 줄. 대화 내용은 넣지 않는다."""
        with self._lock:
            self._expire()
            return [summarize(job) for job in sorted(self.jobs.values(), key=lambda j: j.created_at)]

    def settled(self) -> bool:
        with self._lock:
            self._expire()
            return all(job.state in (DONE, FAILED) for job in self.jobs.values())


def summarize(job: FakeJob) -> dict:
    row: dict[str, Any] = {
        "job_id": job.id,
        "audio": job.audio_path.name,
        "state": job.state,
        "attempt": job.attempt,
        "history": list(job.history),
    }
    if job.claimed_at and job.finished_at:
        row["seconds"] = round(job.finished_at - job.claimed_at, 1)
    if job.error:
        row["error"] = job.error["code"]
    if job.result:
        result = job.result
        meta = result.get("meta", {})
        row["audio_seconds"] = meta.get("audio_seconds")
        row["processing_seconds"] = meta.get("processing_seconds")
        row["engine"] = meta.get("engine")
        row["roles"] = [speaker.get("role") for speaker in result.get("speakers", [])]
        row["report_draft_chars"] = {
            key: len(value)
            for key, value in result.get("report_draft", {}).items()
            if isinstance(value, str) and value
        }
        row["transcript_turns"] = len(result.get("transcript", []))
    return row


class ClaimBody(BaseModel):
    worker_id: str = Field("", max_length=128)


class ResultBody(BaseModel):
    attempt: int = Field(ge=1)
    result: dict


class FailureBody(BaseModel):
    attempt: int = Field(ge=1)
    code: str = Field(min_length=1, max_length=64)
    message: str = Field("", max_length=500)
    retryable: bool = False


class NewJobBody(BaseModel):
    audio_path: str
    department: str | None = None
    speakers: int | None = Field(None, ge=1, le=6)
    consult_date: str | None = None
    questions: dict[str, str] | None = None


def create_fake_app(
    key: str,
    *,
    lease_seconds: float = 3600,
    max_attempts: int = 3,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    if len(key) < MIN_KEY_LENGTH:
        raise ValueError(f"열쇠는 {MIN_KEY_LENGTH}자 이상이어야 합니다.")

    app = FastAPI(title="가짜 보들 서버", docs_url=None, redoc_url=None, openapi_url=None)
    board = Board(lease_seconds=lease_seconds, max_attempts=max_attempts, clock=clock)
    app.state.board = board

    def authorize(request: Request) -> None:
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), key.encode()):
            raise HTTPException(401, "열쇠가 없거나 틀립니다.", headers={"WWW-Authenticate": "Bearer"})

    @app.post(f"{API_PREFIX}/claim", dependencies=[Depends(authorize)])
    def claim(body: ClaimBody, request: Request) -> Response:
        job = board.claim()
        if job is None:
            return Response(status_code=204)
        base = str(request.base_url).rstrip("/")
        payload = {
            "job_id": job.id,
            "attempt": job.attempt,
            "audio_url": f"{base}/fake/audio/{job.id}?token={job.audio_token}",
            "department": job.department,
            "speakers": job.speakers,
            "consult_date": job.consult_date,
            "questions": job.questions,
        }
        return Response(json.dumps(payload, ensure_ascii=False), media_type="application/json")

    @app.post(f"{API_PREFIX}/{{job_id}}/result", status_code=204, dependencies=[Depends(authorize)])
    def result(job_id: str, body: ResultBody) -> Response:
        board.complete(job_id, body.attempt, body.result)
        return Response(status_code=204)

    @app.post(f"{API_PREFIX}/{{job_id}}/failure", status_code=204, dependencies=[Depends(authorize)])
    def failure(job_id: str, body: FailureBody) -> Response:
        board.fail(job_id, body.attempt, {"code": body.code, "message": body.message}, retryable=body.retryable)
        return Response(status_code=204)

    # 여기부터는 약속에 없는, 시험하는 사람을 위한 것이다.

    @app.get("/fake/audio/{job_id}")
    def audio(job_id: str, token: str = Query(...)) -> FileResponse:
        # 진짜에서는 저장소가 만들어 주는 짧은 수명의 서명 주소가 이 자리에 온다.
        return FileResponse(board.audio_for(job_id, token), media_type="application/octet-stream")

    @app.get("/fake/jobs", dependencies=[Depends(authorize)])
    def jobs() -> list[dict]:
        return board.overview()

    @app.post("/fake/jobs", status_code=201, dependencies=[Depends(authorize)])
    def add(body: NewJobBody) -> dict:
        path = Path(body.audio_path).expanduser()
        if not path.is_file():
            raise HTTPException(422, "그런 파일이 없습니다.")
        job = board.add(
            path,
            department=body.department,
            speakers=body.speakers,
            consult_date=body.consult_date,
            questions=body.questions,
        )
        return {"job_id": job.id}

    return app


def print_overview(rows: list[dict]) -> None:
    for row in rows:
        line = f"  {row['audio']:<16} {row['state']:<10} {row['attempt']}번째"
        if "seconds" in row:
            line += f"  가져간 뒤 {row['seconds']}초"
        if "error" in row:
            line += f"  오류: {row['error']}"
        print(line)
        if "roles" in row:
            print(f"      녹음 {row['audio_seconds']}초 → 분석 {row['processing_seconds']}초 | 모델 {row['engine']}")
            print(f"      역할 {row['roles']} | 대화 {row['transcript_turns']}마디")
            print(f"      리포트 칸(글자 수) {row['report_draft_chars']}")
        if row["history"]:
            print(f"      지난 일: {', '.join(row['history'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="시험용 가짜 보들 서버 (127.0.0.1 에서만 듣는다)")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--audio", action="append", default=[], type=Path, help="일감으로 넣을 녹음 (여러 번 줄 수 있다)")
    parser.add_argument("--speakers", type=int, default=None, help="넣는 녹음의 사람 수")
    parser.add_argument("--department", default=None, help="넣는 녹음의 진료과")
    parser.add_argument("--consult-date", default=None, help="진료 날짜 YYYY-MM-DD")
    parser.add_argument("--lease-seconds", type=float, default=3600, help="일감을 가져간 뒤 끝내야 하는 시간")
    parser.add_argument("--exit-when-done", action="store_true", help="넣은 일감이 모두 끝나면 요약을 찍고 끝낸다")
    args = parser.parse_args(argv)

    key = os.environ.get("VOICE_WORKER_KEY", "")
    if len(key) < MIN_KEY_LENGTH:
        print(f"환경 변수 VOICE_WORKER_KEY 에 {MIN_KEY_LENGTH}자 이상의 열쇠를 넣으세요.", file=sys.stderr)
        return 2
    for path in args.audio:
        if not path.is_file():
            print(f"그런 파일이 없습니다: {path}", file=sys.stderr)
            return 2
    if args.exit_when_done and not args.audio:
        print("--exit-when-done 은 --audio 와 같이 씁니다.", file=sys.stderr)
        return 2

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    app = create_fake_app(key, lease_seconds=args.lease_seconds)
    board: Board = app.state.board
    for path in args.audio:
        board.add(path, department=args.department, speakers=args.speakers, consult_date=args.consult_date)

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning", server_header=False)
    )

    if args.exit_when_done:
        def watch() -> None:
            while not board.settled():
                time.sleep(1)
            server.should_exit = True

        threading.Thread(target=watch, daemon=True).start()

    print(f"가짜 보들 서버: http://127.0.0.1:{args.port}  (일감 {len(args.audio)}건)", flush=True)
    server.run()

    rows = board.overview()
    print("\n일감판")
    print_overview(rows)
    return 0 if rows and all(row["state"] == DONE for row in rows) else (0 if not rows else 1)


if __name__ == "__main__":
    raise SystemExit(main())
