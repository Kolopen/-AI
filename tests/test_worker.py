"""작업기: 보들 서버에서 일감을 가져와 분석하고 결과를 올린다.

가짜 보들 서버를 진짜로 띄워 놓고 HTTP 로 주고받는다. 약속(docs/worker-contract.md)이
양쪽에서 맞는지를 같이 본다. 분석 자체는 가짜로 바꿔 끼운다.
"""

import datetime as dt
import logging
import socket
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from voice_ai.fake_bodeul import DONE, FAILED, QUEUED, create_fake_app  # noqa: E402
from voice_ai.pipeline import AnalysisError  # noqa: E402
from voice_ai.worker import (  # noqa: E402
    Client,
    Rejected,
    Unreachable,
    Worker,
    WorkerSettings,
)

KEY = "w" * 40
RESULT = {
    "report_draft": {"medication_notes": "[00:45] 3일 약 같이 드릴게요."},
    "speakers": [{"role": "DOCTOR", "confidence": 0.9}],
    "transcript": [{"speaker": 0, "text": "3일 약 같이 드릴게요."}],
    "meta": {"engine": "fake", "audio_seconds": 10.0, "processing_seconds": 1.0},
}


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class FakeAnalyzer:
    def __init__(self, *, error=None, during=None):
        self.error = error
        self.during = during
        self.calls = []
        self.seen_path = None
        self.seen_bytes = None

    def run(self, audio_path, **params):
        self.seen_path = audio_path
        self.seen_bytes = audio_path.read_bytes()
        self.calls.append(params)
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return RESULT


@pytest.fixture
def bodeul():
    clock = Clock()
    app = create_fake_app(KEY, lease_seconds=100, max_attempts=3, clock=clock)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "가짜 보들 서버가 뜨지 않았습니다"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield SimpleNamespace(url=f"http://127.0.0.1:{port}", board=app.state.board, clock=clock)
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "진료.m4a"
    path.write_bytes(b"fake-audio")
    return path


def settings(url, **overrides):
    return WorkerSettings(base_url=url, key=KEY, allow_local_http=True, **overrides)


def make_worker(bodeul, analyzer=None, **overrides):
    analyzer = analyzer or FakeAnalyzer()
    worker = Worker(analyzer, settings(bodeul.url), sleep=lambda seconds: None, **overrides)
    return worker, analyzer


def test_일감을_가져와_분석하고_결과를_올린다(bodeul, audio):
    job = bodeul.board.add(
        audio, department="신경과", speakers=3, consult_date="2026-12-08", questions={"q1": "약을 줄여도 되나요"}
    )
    worker, analyzer = make_worker(bodeul)

    assert worker.run_once() is True

    assert analyzer.seen_bytes == b"fake-audio"
    assert analyzer.calls == [
        {
            "department": "신경과",
            "speakers": 3,
            "consult_date": dt.date(2026, 12, 8),
            "questions": {"q1": "약을 줄여도 되나요"},
        }
    ]
    assert job.state == DONE
    assert job.result == {**RESULT, "meta": {**RESULT["meta"], "department_requested": "신경과"}}


def test_사전이_없는_진료과는_실패시키지_않고_공통_사전으로_돌린다(bodeul, audio):
    job = bodeul.board.add(audio, department="가정의학과", speakers=2)
    worker, analyzer = make_worker(bodeul)

    assert worker.run_once() is True

    assert analyzer.calls[0]["department"] is None
    assert job.state == DONE
    assert job.result["meta"]["department_requested"] == "가정의학과"


def test_세부_진료과는_같은_계열_사전을_쓰고_적힌_이름은_남긴다(bodeul, audio):
    job = bodeul.board.add(audio, department="소화기 내과", speakers=2)
    worker, analyzer = make_worker(bodeul)

    assert worker.run_once() is True

    assert analyzer.calls[0]["department"] == "내과"
    assert job.result["meta"]["department_requested"] == "소화기 내과"


def test_진료과가_없으면_공통_사전이고_비어_있다고_남긴다(bodeul, audio):
    job = bodeul.board.add(audio, speakers=2)
    worker, analyzer = make_worker(bodeul)

    assert worker.run_once() is True

    assert analyzer.calls[0]["department"] is None
    assert job.result["meta"]["department_requested"] is None


def test_일감이_없으면_아무것도_하지_않는다(bodeul):
    worker, analyzer = make_worker(bodeul)

    assert worker.run_once() is False
    assert analyzer.calls == []


def test_분석이_끝나면_녹음을_지운다(bodeul, audio):
    bodeul.board.add(audio)
    worker, analyzer = make_worker(bodeul)

    worker.run_once()

    assert not analyzer.seen_path.exists()
    assert audio.exists()  # 보들 서버 쪽 원본은 건드리지 않는다


def test_분석할_수_없는_녹음은_다시_하지_않는_실패로_알린다(bodeul, audio):
    job = bodeul.board.add(audio)
    worker, analyzer = make_worker(bodeul, FakeAnalyzer(error=AnalysisError("unreadable_audio", "녹음 파일을 읽을 수 없습니다.")))

    worker.run_once()

    assert job.state == FAILED
    assert job.error == {"code": "unreadable_audio", "message": "녹음 파일을 읽을 수 없습니다."}
    assert not analyzer.seen_path.exists()
    assert worker.run_once() is False  # 다시 내주지 않는다


def test_뜻밖의_오류는_내용을_밖으로_내보내지_않고_다시_하게_한다(bodeul, audio, caplog):
    job = bodeul.board.add(audio)
    worker, _ = make_worker(bodeul, FakeAnalyzer(error=RuntimeError("환자가 한 말이 섞인 오류")))

    with caplog.at_level(logging.DEBUG):
        worker.run_once()

    assert job.state == QUEUED
    assert job.history == ["1번째 실패: internal_error"]
    assert "환자가 한 말" not in caplog.text


def test_세_번_해도_안_되면_실패로_끝난다(bodeul, audio):
    job = bodeul.board.add(audio)
    worker, analyzer = make_worker(bodeul, FakeAnalyzer(error=RuntimeError("x")))

    while worker.run_once():
        pass

    assert len(analyzer.calls) == 3
    assert job.state == FAILED
    assert job.error["code"] == "internal_error"
    assert "x" not in job.error["message"]


def test_기한이_지난_결과는_받지_않고_다시_내준다(bodeul, audio):
    job = bodeul.board.add(audio)
    slow, _ = make_worker(bodeul, FakeAnalyzer(during=lambda: setattr(bodeul.clock, "now", bodeul.clock.now + 101)))

    slow.run_once()

    # 늦게 온 결과는 버려지고 일감은 다시 대기로 돌아가 있다.
    assert job.state == QUEUED
    assert job.result is None

    fast, _ = make_worker(bodeul)
    fast.run_once()

    assert job.state == DONE
    assert job.attempt == 2
    assert job.history == ["1번째 기한 지남"]


def test_가져갈_때마다_녹음_주소가_바뀌고_지난_주소는_죽는다(bodeul, audio):
    job = bodeul.board.add(audio)
    client = Client(settings(bodeul.url))

    first = client.claim()
    bodeul.clock.now += 101
    second = client.claim()

    assert (first["job_id"], first["attempt"]) == (job.id, 1)
    assert (second["job_id"], second["attempt"]) == (job.id, 2)
    assert first["audio_url"] != second["audio_url"]
    target = audio.parent / "받은것"
    from voice_ai.fetch import download

    with pytest.raises(AnalysisError, match="받아 오지 못했습니다"):
        download(first["audio_url"], target, max_bytes=100, timeout=5)
    download(second["audio_url"], target, max_bytes=100, timeout=5)
    assert target.read_bytes() == b"fake-audio"


def test_열쇠가_틀리면_일감을_주지_않는다(bodeul, audio):
    bodeul.board.add(audio)
    worker = Worker(
        FakeAnalyzer(),
        WorkerSettings(base_url=bodeul.url, key="x" * 40, allow_local_http=True),
        sleep=lambda seconds: None,
    )

    with pytest.raises(Rejected) as caught:
        worker.run_once()

    assert caught.value.status == 401


def test_보들_서버가_꺼져_있으면_닿지_못했다고_알린다():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    worker = Worker(FakeAnalyzer(), settings(f"http://127.0.0.1:{port}"), sleep=lambda seconds: None)

    with pytest.raises(Unreachable):
        worker.run_once()


def test_가짜_보들_서버도_결과의_모양을_본다(bodeul, audio):
    bodeul.board.add(audio)
    client = Client(settings(bodeul.url))
    job = client.claim()

    with pytest.raises(Rejected) as caught:
        client.submit_result(job["job_id"], job["attempt"], {"report_draft": {}})

    assert caught.value.status == 422


# ---- 여기부터는 보들 서버 없이, 창구를 가짜로 바꿔 끼워 본다 ----


class StubClient:
    def __init__(self, job=None, *, result_errors=(), claim_errors=()):
        self.job = job
        self.result_errors = list(result_errors)
        self.claim_errors = list(claim_errors)
        self.results = []
        self.failures = []
        self.claims = 0

    def claim(self):
        self.claims += 1
        if self.claim_errors:
            error = self.claim_errors.pop(0)
            if error is not None:
                raise error
        job, self.job = self.job, None
        return job

    def submit_result(self, job_id, attempt, result):
        if self.result_errors:
            raise self.result_errors.pop(0)
        self.results.append((job_id, attempt, result))

    def submit_failure(self, job_id, attempt, *, code, message, retryable):
        self.failures.append((job_id, attempt, code, retryable))


def stub_worker(job, *, hosts=frozenset({"storage.example.com"}), analyzer=None, **overrides):
    client = StubClient(job, **{k: overrides.pop(k) for k in ("result_errors", "claim_errors") if k in overrides})
    fetched = []

    def fetch(url, target, *, max_bytes, timeout):
        fetched.append(url)
        target.write_bytes(b"from:" + url.encode())

    slept = []
    worker = Worker(
        analyzer or FakeAnalyzer(),
        WorkerSettings(base_url="https://bodeul.example.com", key=KEY, allowed_audio_hosts=hosts),
        client=client,
        fetch=fetch,
        sleep=slept.append,
        **overrides,
    )
    return worker, client, fetched, slept


def job(**overrides):
    return {"job_id": "j1", "attempt": 1, "audio_url": "https://storage.example.com/a.m4a", **overrides}


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/a.m4a",
        "http://storage.example.com/a.m4a",
        "http://127.0.0.1:8080/a.m4a",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "https://user:pw@storage.example.com/a.m4a",
    ],
)
def test_허용하지_않은_곳의_녹음은_받아_오지_않는다(url):
    worker, client, fetched, _ = stub_worker(job(audio_url=url))

    assert worker.run_once() is True

    assert fetched == []
    assert client.failures == [("j1", 1, "bad_job", False)]


@pytest.mark.parametrize(
    "broken",
    [
        {"audio_url": None},
        {"speakers": "둘"},
        {"speakers": 0},
        {"speakers": True},
        {"consult_date": "12월 8일"},
        {"questions": ["약을 줄여도 되나요"]},
        {"department": 3},
    ],
)
def test_모양이_틀린_일감은_돌리지_않고_실패로_알린다(broken):
    worker, client, fetched, _ = stub_worker(job(**broken))

    worker.run_once()

    assert fetched == []
    assert client.failures == [("j1", 1, "bad_job", False)]


def test_어느_일감인지_모르면_건너뛴다():
    worker, client, fetched, _ = stub_worker({"audio_url": "https://storage.example.com/a.m4a"})

    assert worker.run_once() is True

    assert fetched == []
    assert client.results == [] and client.failures == []


def test_받아_오다_끊긴_것은_다시_하게_한다():
    def fetch(url, target, *, max_bytes, timeout):
        raise AnalysisError("audio_download_failed", "녹음을 받아 오지 못했습니다.")

    worker, client, _, _ = stub_worker(job())
    worker._fetch = fetch

    worker.run_once()

    assert client.failures == [("j1", 1, "audio_download_failed", True)]


def test_결과를_못_올리면_간격을_두고_다시_올린다():
    worker, client, _, slept = stub_worker(
        job(), result_errors=[Unreachable("끊김"), Unreachable("끊김")], retry_delays=(2, 5, 15)
    )

    worker.run_once()

    assert slept == [2, 5]
    assert client.results == [("j1", 1, {**RESULT, "meta": {**RESULT["meta"], "department_requested": None}})]


def test_끝내_못_올리면_버린다():
    worker, client, _, slept = stub_worker(job(), result_errors=[Unreachable("끊김")] * 3, retry_delays=(2, 5))

    assert worker.run_once() is True

    assert slept == [2, 5]
    assert client.results == []


def test_넘어간_일감의_결과는_다시_올리지_않는다():
    worker, client, _, slept = stub_worker(job(), result_errors=[Rejected(409)])

    worker.run_once()

    assert slept == []
    assert client.results == []


def test_계속_돌면서_닿지_않으면_쉬는_시간을_늘린다():
    worker, client, _, slept = stub_worker(None, claim_errors=[Unreachable("x")] * 4 + [None])
    original = slept.append

    def sleep(seconds):
        original(seconds)
        if len(slept) == 6:
            worker.stop()

    worker._sleep = sleep
    worker.run_forever()

    # 10, 20, 40, 60초로 늘다가, 다시 닿으면 평소 간격(10초)으로 돌아온다.
    assert slept == [10, 20, 40, 60, 10, 10]


def test_일감이_밀려_있으면_쉬지_않고_이어서_가져간다():
    worker, client, _, slept = stub_worker(job())
    original = slept.append

    def sleep(seconds):
        original(seconds)
        worker.stop()

    worker._sleep = sleep
    worker.run_forever()

    assert client.claims == 2  # 한 건 처리한 뒤 바로 한 번 더 물었다
    assert slept == [10]


def test_열쇠가_거절되면_천천히_다시_본다():
    worker, client, _, slept = stub_worker(None, claim_errors=[Rejected(401)])
    original = slept.append

    def sleep(seconds):
        original(seconds)
        worker.stop()

    worker._sleep = sleep
    worker.run_forever()

    assert slept == [60]


@pytest.mark.parametrize(
    ("url", "allow", "ok"),
    [
        ("https://bodeul.example.com", False, True),
        ("http://bodeul.example.com", False, False),
        ("http://bodeul.example.com", True, False),
        ("http://127.0.0.1:8090", False, False),
        ("http://127.0.0.1:8090", True, True),
        ("http://localhost:8090", True, True),
        ("https://user:pw@bodeul.example.com", False, False),
        ("ftp://bodeul.example.com", True, False),
    ],
)
def test_보들_서버_주소는_https_여야_한다(url, allow, ok):
    if ok:
        WorkerSettings(base_url=url, key=KEY, allow_local_http=allow)
    else:
        with pytest.raises(ValueError):
            WorkerSettings(base_url=url, key=KEY, allow_local_http=allow)


def test_열쇠가_짧으면_띄우지_않는다():
    with pytest.raises(ValueError, match="32자"):
        WorkerSettings(base_url="https://bodeul.example.com", key="짧다")


def test_환경_변수에서_설정을_읽는다():
    got = WorkerSettings.from_env(
        {
            "VOICE_WORKER_URL": "https://bodeul.example.com/",
            "VOICE_WORKER_KEY": KEY,
            "VOICE_API_AUDIO_HOSTS": "Storage.example.com, cdn.example.com",
            "VOICE_API_MAX_AUDIO_MB": "50",
            "VOICE_WORKER_POLL_SECONDS": "3",
        }
    )

    assert got.base_url == "https://bodeul.example.com"
    assert got.allowed_audio_hosts == {"storage.example.com", "cdn.example.com"}
    assert got.max_audio_bytes == 50 * 1024 * 1024
    assert got.poll_seconds == 3
    assert got.allow_local_http is False

    with pytest.raises(RuntimeError, match="VOICE_WORKER_KEY"):
        WorkerSettings.from_env({"VOICE_WORKER_URL": "https://bodeul.example.com"})
