"""녹음 파일 하나를 받아 분석 결과까지 한 번에 낸다.

명령줄에서는 `voice-transcribe` 와 `voice-analyze` 를 차례로 부르고 사이에
파일을 둔다. 서버는 요청마다 프로세스를 띄울 수 없다. 모델을 올리는 데만
몇 초가 걸리고 GPU 메모리를 요청 수만큼 쓰게 된다. 그래서 모델을 한 번
올려 두고 녹음만 바꿔 넣는다.

본문은 faster-whisper(추가 학습본)로 받아 적는다. 맞대기 모델은 없어도 돈다.
그때는 두 엔진이 엇갈린 자리를 표시하지 못할 뿐이다.

맞대기 모델은 두 가지를 받는다.

- faster-whisper 폴더: 본문과 다른 학습본. 라이선스가 MIT 라 판매본에 넣을 수 있다.
- SenseVoice `model.onnx` + `tokens.txt`: 본문과 뼈대가 달라 더 많이 잡아내지만,
  가중치의 상업 이용 허락이 확인되지 않았다. 시험에만 쓴다.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import terminology

logger = logging.getLogger("voice_ai.pipeline")

MAIN_ENGINE = "faster-whisper"
SENSEVOICE = "sensevoice"

# 이보다 짧으면 진료 녹음이 아니다. 잘못 올린 파일로 본다.
MIN_AUDIO_SECONDS = 1.0


class AnalysisError(Exception):
    """부른 쪽에 그대로 알려줄 수 있는 실패. `code` 는 바뀌지 않는 이름이다."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Settings:
    model: Path
    segmentation: Path
    embedding: Path
    compare_model: Path | None = None
    compare_tokens: Path | None = None
    device: str = "auto"
    threads: int = 4
    speakers: int = 2
    # 비우면 장치에 맞는 기본값(GPU float16, CPU int8)을 쓴다.
    compute_type: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """환경 변수에서 읽는다. 빠진 것은 이름을 대고 멈춘다."""
        env = os.environ if env is None else env
        missing = [
            name
            for name in ("VOICE_MODEL", "VOICE_SEGMENTATION", "VOICE_EMBEDDING")
            if not env.get(name)
        ]
        if missing:
            raise RuntimeError(f"환경 변수가 없습니다: {', '.join(missing)}")

        compare_model = env.get("VOICE_COMPARE_MODEL")
        compare_tokens = env.get("VOICE_COMPARE_TOKENS")
        if compare_tokens and not compare_model:
            raise RuntimeError("VOICE_COMPARE_TOKENS 만 있고 VOICE_COMPARE_MODEL 이 없습니다.")
        return cls(
            model=Path(env["VOICE_MODEL"]),
            segmentation=Path(env["VOICE_SEGMENTATION"]),
            embedding=Path(env["VOICE_EMBEDDING"]),
            compare_model=Path(compare_model) if compare_model else None,
            compare_tokens=Path(compare_tokens) if compare_tokens else None,
            device=env.get("VOICE_DEVICE", "auto"),
            threads=int(env.get("VOICE_THREADS", "4")),
            speakers=int(env.get("VOICE_SPEAKERS", "2")),
            compute_type=env.get("VOICE_COMPUTE_TYPE") or None,
        )


def compare_engine(settings: Settings) -> str | None:
    """맞대기를 무엇으로 할지. 토큰 파일을 같이 주면 SenseVoice, 아니면 faster-whisper."""
    if settings.compare_model is None:
        return None
    return SENSEVOICE if settings.compare_tokens is not None else MAIN_ENGINE


class Pipeline:
    """모델을 올려 두고 녹음을 하나씩 분석한다. 한 번에 한 건만 돌린다."""

    def __init__(self, settings: Settings) -> None:
        # 서버만 띄울 때도 sherpa-onnx, faster-whisper 가 있어야 하므로 여기서 읽는다.
        from . import transcribe

        for path in (settings.segmentation, settings.embedding):
            if not path.is_file():
                raise RuntimeError(f"모델 파일이 없습니다: {path}")

        self.settings = settings
        self._transcribe = transcribe
        self._main = transcribe.build_recognizer(
            MAIN_ENGINE,
            model=settings.model,
            tokens=Path(),
            num_threads=settings.threads,
            device=settings.device,
            compute_type=settings.compute_type,
        )
        self._compare = None
        self._compare_engine = compare_engine(settings)
        if self._compare_engine == SENSEVOICE:
            logger.warning(transcribe.SENSEVOICE_NOTICE)
            self._compare = transcribe.build_recognizer(
                SENSEVOICE,
                model=settings.compare_model,
                tokens=settings.compare_tokens,
                num_threads=settings.threads,
            )
        elif self._compare_engine == MAIN_ENGINE:
            self._compare = transcribe.build_recognizer(
                MAIN_ENGINE,
                model=settings.compare_model,
                tokens=Path(),
                num_threads=settings.threads,
                device=settings.device,
                compute_type=settings.compute_type,
            )

    def describe(self) -> dict:
        """어떤 모델로 돌고 있는지. 상태 확인과 결과에 같이 싣는다."""
        return {
            "engine": self.settings.model.name,
            "compare_engine": self._compare_name(),
            "departments": terminology.available(),
        }

    def _compare_name(self) -> str | None:
        model = self.settings.compare_model
        if model is None:
            return None
        # SenseVoice 는 파일을 가리키므로 그 폴더 이름이 모델 이름이다.
        return model.parent.name if self._compare_engine == SENSEVOICE else model.name

    def run(
        self,
        audio_path: Path,
        *,
        department: str | None = None,
        speakers: int | None = None,
        consult_date: dt.date | None = None,
        questions: dict[str, str] | None = None,
    ) -> dict:
        from .analyze import analyze_chunks

        t = self._transcribe
        started = time.monotonic()

        if department and department not in terminology.available():
            raise AnalysisError(
                "unknown_department",
                f"'{department}' 사전이 없습니다. 있는 것: {', '.join(terminology.available())}",
            )

        try:
            audio = t.load_audio(audio_path)
        except Exception as error:  # noqa: BLE001 - 디코더가 무엇을 던질지 모른다
            raise AnalysisError("unreadable_audio", "녹음 파일을 읽을 수 없습니다.") from error

        seconds = len(audio) / t.SAMPLE_RATE
        if seconds < MIN_AUDIO_SECONDS:
            raise AnalysisError("audio_too_short", "녹음이 너무 짧습니다.")

        speakers = speakers or self.settings.speakers
        turns = t.diarize(
            audio,
            segmentation_model=self.settings.segmentation,
            embedding_model=self.settings.embedding,
            num_speakers=speakers,
            num_threads=self.settings.threads,
        )
        if not turns:
            raise AnalysisError("no_speech", "녹음에서 말소리를 찾지 못했습니다.")

        dropped: dict = {}
        chunks = self._main.transcribe_packed(
            audio,
            turns,
            min_chunk_duration=t.default_min_chunk(MAIN_ENGINE),
            report=dropped,
        )
        if not chunks:
            raise AnalysisError("no_speech", "받아 적을 수 있는 말이 없었습니다.")

        compare_chunks = None
        if self._compare_engine == MAIN_ENGINE:
            compare_chunks = self._compare.transcribe_packed(
                audio, turns, min_chunk_duration=t.default_min_chunk(MAIN_ENGINE)
            )
        elif self._compare_engine == SENSEVOICE:
            # 잡음 제거는 하지 않는다. 창구 잡음이 깔린 녹음에서 켜면 작은 말소리가
            # 같이 깎여 세 엔진 모두 빠뜨림이 늘었다.
            compare_chunks = t.transcribe_turns(
                audio,
                turns,
                recognizer=self._compare,
                max_chunk_duration=t.default_max_chunk(SENSEVOICE),
                min_chunk_duration=t.default_min_chunk(SENSEVOICE),
            )

        try:
            payload = analyze_chunks(
                chunks,
                compare_chunks=compare_chunks,
                department=department,
                consult_date=consult_date,
                questions=questions,
            )
        except ValueError as error:
            raise AnalysisError("no_speech", str(error)) from error

        payload["meta"] = {
            **self.describe(),
            "department": department,
            "speakers_requested": speakers,
            "audio_seconds": round(seconds, 1),
            "speech_seconds": round(sum(end - start for _, start, end in turns) / 1000, 1),
            "processing_seconds": round(time.monotonic() - started, 1),
            "compared": compare_chunks is not None,
        }
        payload["meta"].pop("departments")
        return payload
