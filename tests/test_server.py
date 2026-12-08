"""분석 API 서버.

모델 없이 돈다. 분석기 자리에 가짜를 끼워 접수·조회·삭제와 인증만 본다.
녹음과 결과는 합성이다.
"""

import asyncio
import datetime as dt
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from voice_ai.pipeline import AnalysisError  # noqa: E402
from voice_ai.server import ServerSettings, check_audio_url, create_app, download  # noqa: E402

KEY = "k" * 40
AUTH = {"Authorization": f"Bearer {KEY}"}
HOSTS = frozenset({"storage.example.com"})


class FakeAnalyzer:
    """부른 값을 적어 두고 정해 둔 결과를 돌려준다."""

    def __init__(self, *, error: Exception | None = None, gate: threading.Event | None = None):
        self.calls: list[dict] = []
        self.error = error
        self.gate = gate
        self.seen_bytes: bytes | None = None
        self.seen_path: Path | None = None

    def describe(self) -> dict:
        return {"engine": "fake", "compare_engine": None, "departments": ["내과"]}

    def run(self, audio_path, **params):
        self.seen_path = audio_path
        self.seen_bytes = audio_path.read_bytes()
        self.calls.append(params)
        if self.gate is not None:
            self.gate.wait(5)
        if self.error is not None:
            raise self.error
        return {"report_draft": {"medication_notes": "[00:45] 3일 약 같이 드릴게요."}}


def make(analyzer=None, **overrides):
    analyzer = analyzer or FakeAnalyzer()
    settings = ServerSettings(api_key=KEY, allowed_audio_hosts=HOSTS, **overrides)

    def fetch(url, target, *, max_bytes, timeout):
        target.write_bytes(b"from:" + url.encode())

    return TestClient(create_app(analyzer, settings, fetch=fetch)), analyzer


def wait_for(client, job_id, *, until=("done", "failed")):
    for _ in range(200):
        body = client.get(f"/v1/analyses/{job_id}", headers=AUTH).json()
        if body["status"] in until:
            return body
        time.sleep(0.01)
    raise AssertionError(f"끝나지 않았습니다: {body}")


def test_올린_녹음을_분석하고_결과를_돌려준다():
    client, analyzer = make()

    accepted = client.post(
        "/v1/analyses/upload?department=내과&speakers=3&consult_date=2026-10-02&reference=r-1",
        content=b"fake-audio",
        headers=AUTH,
    )

    assert accepted.status_code == 202
    job_id = accepted.json()["id"]
    assert accepted.headers["location"] == f"/v1/analyses/{job_id}"

    body = wait_for(client, job_id)
    assert body["status"] == "done"
    assert body["reference"] == "r-1"
    assert body["result"]["report_draft"]["medication_notes"].endswith("드릴게요.")
    assert analyzer.seen_bytes == b"fake-audio"
    assert analyzer.calls == [
        {"department": "내과", "speakers": 3, "consult_date": dt.date(2026, 10, 2), "questions": None}
    ]


def test_주소로_맡기면_받아_와서_분석한다():
    client, analyzer = make()

    accepted = client.post(
        "/v1/analyses",
        json={
            "audio_url": "https://storage.example.com/a.m4a?sig=1",
            "questions": {"q1": "약을 줄여도 되나요"},
        },
        headers=AUTH,
    )

    assert accepted.status_code == 202
    assert wait_for(client, accepted.json()["id"])["status"] == "done"
    assert analyzer.seen_bytes == b"from:https://storage.example.com/a.m4a?sig=1"
    assert analyzer.calls[0]["questions"] == {"q1": "약을 줄여도 되나요"}


def test_분석이_끝나면_녹음을_지운다():
    client, analyzer = make()

    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]
    wait_for(client, job_id)

    assert not analyzer.seen_path.exists()


def test_실패해도_녹음을_지우고_이유를_알려준다():
    client, analyzer = make(FakeAnalyzer(error=AnalysisError("no_speech", "말소리를 찾지 못했습니다.")))

    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]
    body = wait_for(client, job_id)

    assert body["status"] == "failed"
    assert body["error"] == {"code": "no_speech", "message": "말소리를 찾지 못했습니다."}
    assert "result" not in body
    assert not analyzer.seen_path.exists()


def test_뜻밖의_오류는_내용을_밖으로_내보내지_않는다():
    """예외 글에 전사가 섞여 있을 수 있다."""
    client, _ = make(FakeAnalyzer(error=RuntimeError("환자가 말한 내용")))

    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]
    body = wait_for(client, job_id)

    assert body["error"]["code"] == "internal_error"
    assert "환자가 말한 내용" not in str(body)


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}])
def test_열쇠_없이는_아무것도_못_한다(headers):
    client, analyzer = make()

    assert client.post("/v1/analyses/upload", content=b"x", headers=headers).status_code == 401
    assert client.get("/v1/analyses/anything", headers=headers).status_code == 401
    assert client.delete("/v1/analyses/anything", headers=headers).status_code == 401
    assert analyzer.calls == []


def test_상태_확인은_열쇠_없이도_된다():
    client, _ = make()

    body = client.get("/healthz").json()

    assert body["status"] == "ok"
    assert body["engine"] == "fake"


def test_지우면_다시_찾을_수_없다():
    client, _ = make()
    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]
    wait_for(client, job_id)

    assert client.delete(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 204
    assert client.get(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 404
    assert client.delete(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 404


def test_도는_중에_지우면_결과를_남기지_않는다():
    gate = threading.Event()
    client, analyzer = make(FakeAnalyzer(gate=gate))
    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]
    wait_for(client, job_id, until=("running",))

    assert client.delete(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 204
    gate.set()

    assert client.get(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 404
    for _ in range(200):
        if not analyzer.seen_path.exists():
            break
        time.sleep(0.01)
    assert not analyzer.seen_path.exists()


def test_보관_시간이_지난_결과는_사라진다():
    client, _ = make(result_ttl_seconds=0)
    job_id = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH).json()["id"]

    for _ in range(200):
        if client.get(f"/v1/analyses/{job_id}", headers=AUTH).status_code == 404:
            return
        time.sleep(0.01)
    raise AssertionError("결과가 남아 있습니다")


def test_너무_큰_녹음은_받지_않는다():
    client, analyzer = make(max_audio_bytes=4)

    response = client.post("/v1/analyses/upload", content=b"12345", headers=AUTH)

    assert response.status_code == 413
    assert analyzer.calls == []


def test_올리다_끊기면_받던_것을_지우고_조용히_끝낸다(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_ai.server.tempfile.mkdtemp", lambda prefix: str(tmp_path))
    analyzer = FakeAnalyzer()
    app = create_app(analyzer, ServerSettings(api_key=KEY, allowed_audio_hosts=HOSTS))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/analyses/upload",
        "raw_path": b"/v1/analyses/upload",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", f"Bearer {KEY}".encode())],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    incoming = [
        {"type": "http.request", "body": b"half", "more_body": True},
        {"type": "http.disconnect"},
    ]
    sent = []

    async def receive():
        return incoming.pop(0) if incoming else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    # 처리되지 않은 예외로 올라오면 여기서 터진다.
    asyncio.run(app(scope, receive, send))

    assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [400]
    assert list(tmp_path.iterdir()) == []
    assert analyzer.calls == []


def test_빈_본문은_받지_않는다():
    client, _ = make()

    assert client.post("/v1/analyses/upload", content=b"", headers=AUTH).status_code == 422


def test_밀린_분석이_많으면_더_받지_않는다():
    gate = threading.Event()
    client, _ = make(FakeAnalyzer(gate=gate), max_queue=1)
    first = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH)

    second = client.post("/v1/analyses/upload", content=b"fake-audio", headers=AUTH)
    gate.set()

    assert first.status_code == 202
    assert second.status_code == 429
    assert second.headers["retry-after"] == "60"


def test_없는_진료과는_접수하지_않는다():
    client, _ = make()

    response = client.post("/v1/analyses/upload?department=없는과", content=b"x", headers=AUTH)

    assert response.status_code == 422
    assert "없는과" in response.json()["detail"]


@pytest.mark.parametrize(
    "url",
    [
        "http://storage.example.com/a.m4a",          # https 가 아니다
        "https://169.254.169.254/latest/meta-data",  # 클라우드 내부 주소
        "https://localhost/a.m4a",
        "https://evil.example.com/a.m4a",
        "https://storage.example.com.evil.com/a.m4a",
        "https://user:pw@storage.example.com/a.m4a",
        "file:///etc/passwd",
    ],
)
def test_허용하지_않은_주소에서는_녹음을_받아_오지_않는다(url):
    client, analyzer = make()

    response = client.post("/v1/analyses", json={"audio_url": url}, headers=AUTH)

    assert response.status_code == 422
    assert analyzer.calls == []


def test_허용한_호스트의_주소는_받는다():
    check_audio_url("https://storage.example.com/bucket/a.m4a?X-Goog-Signature=abc", HOSTS)


def test_열쇠가_짧으면_서버를_띄우지_않는다():
    with pytest.raises(RuntimeError, match="VOICE_API_KEY"):
        ServerSettings.from_env({"VOICE_API_KEY": "short"})


def test_환경_변수에서_설정을_읽는다():
    settings = ServerSettings.from_env(
        {
            "VOICE_API_KEY": KEY,
            "VOICE_API_AUDIO_HOSTS": "storage.googleapis.com, Firebasestorage.googleapis.com",
            "VOICE_API_MAX_AUDIO_MB": "50",
        }
    )

    assert settings.allowed_audio_hosts == {"storage.googleapis.com", "firebasestorage.googleapis.com"}
    assert settings.max_audio_bytes == 50 * 1024 * 1024


@pytest.fixture
def audio_host(tmp_path):
    """녹음을 내주는 가짜 저장소. 이 컴퓨터 안에서만 돈다."""
    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/moved":
                self.send_response(302)
                self.send_header("Location", "/a.m4a")
                self.end_headers()
                return
            if self.path != "/a.m4a":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", "10")
            self.end_headers()
            self.wfile.write(b"0123456789")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_녹음을_받아_파일에_쓴다(audio_host, tmp_path):
    target = tmp_path / "a.audio"

    download(f"{audio_host}/a.m4a", target, max_bytes=100, timeout=5)

    assert target.read_bytes() == b"0123456789"


def test_받아_오다가_크기를_넘으면_멈춘다(audio_host, tmp_path):
    with pytest.raises(AnalysisError) as caught:
        download(f"{audio_host}/a.m4a", tmp_path / "a.audio", max_bytes=5, timeout=5)

    assert caught.value.code == "audio_too_large"


@pytest.mark.parametrize("path", ["/missing.m4a", "/moved"])
def test_없는_녹음과_다른_곳으로_넘기는_주소는_받지_않는다(audio_host, tmp_path, path):
    """넘기는 주소를 따라가면 허용 목록 밖으로 나갈 수 있다."""
    with pytest.raises(AnalysisError) as caught:
        download(f"{audio_host}{path}", tmp_path / "a.audio", max_bytes=100, timeout=5)

    assert caught.value.code == "audio_download_failed"


def test_맞대기_엔진은_주는_것에_따라_정한다(tmp_path):
    """토큰 파일을 같이 주면 SenseVoice, 폴더만 주면 본문과 같은 faster-whisper."""
    from voice_ai.pipeline import Settings, compare_engine

    base = {"VOICE_MODEL": "m", "VOICE_SEGMENTATION": "s", "VOICE_EMBEDDING": "e"}

    assert compare_engine(Settings.from_env(base)) is None
    assert compare_engine(Settings.from_env({**base, "VOICE_COMPARE_MODEL": "두번째"})) == "faster-whisper"
    assert (
        compare_engine(
            Settings.from_env({**base, "VOICE_COMPARE_MODEL": "m.onnx", "VOICE_COMPARE_TOKENS": "t.txt"})
        )
        == "sensevoice"
    )
    assert Settings.from_env(base).compute_type is None
    assert Settings.from_env({**base, "VOICE_COMPUTE_TYPE": "float32"}).compute_type == "float32"
    with pytest.raises(RuntimeError, match="VOICE_COMPARE_MODEL"):
        Settings.from_env({**base, "VOICE_COMPARE_TOKENS": "t.txt"})


def test_API_설명_화면은_켜야만_보인다():
    """열쇠 없이 보이는 화면이다. 운영에서는 닫혀 있어야 한다."""
    closed, _ = make()
    assert closed.get("/docs").status_code == 404
    assert closed.get("/openapi.json").status_code == 404

    opened, _ = make(expose_docs=True)
    assert opened.get("/docs").status_code == 200
    assert ServerSettings.from_env({"VOICE_API_KEY": KEY, "VOICE_API_DOCS": "1"}).expose_docs
    assert not ServerSettings.from_env({"VOICE_API_KEY": KEY}).expose_docs
