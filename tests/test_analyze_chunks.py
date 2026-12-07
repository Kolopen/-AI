"""전사 청크에서 결과 사전까지. 서버가 쓰는 길이다. 대화는 합성이다."""

import datetime as dt
import json

import pytest

from voice_ai.analyze import analyze_chunks


def chunk(speaker, start, text):
    return {"speaker": speaker, "start_ms": start, "end_ms": start + 4000, "text": text}


CHUNKS = [
    chunk("speaker_1", 0, "안녕하세요. 어디가 불편해서 오셨어요?"),
    chunk("speaker_2", 5000, "며칠 전부터 기침이 나고 목이 아파요."),
    chunk("speaker_1", 10000, "목이 많이 부었네요. 감기입니다. 3일 약 같이 드릴게요."),
    chunk("speaker_2", 15000, "약은 언제 먹어야 하나요?"),
    chunk("speaker_1", 20000, "하루 세 번 식후에 드세요. 10월 9일에 다시 오세요."),
    chunk("speaker_2", 25000, "네 알겠습니다. 감사합니다."),
]


def test_청크에서_리포트와_대화_전문을_낸다():
    result = analyze_chunks(CHUNKS, consult_date=dt.date(2026, 10, 2))

    assert set(result) >= {
        "speakers", "qa_pairs", "facts", "report_draft", "term_corrections", "operations", "transcript",
    }
    assert "3일" in result["report_draft"]["medication_notes"]
    assert result["report_draft"]["next_visit_at"].startswith("2026-10-09")
    assert [line["speaker"] for line in result["transcript"]] == [
        "speaker_1", "speaker_2", "speaker_1", "speaker_2", "speaker_1", "speaker_2",
    ]
    roles = {line["speaker"]: line["role"] for line in result["transcript"]}
    assert roles["speaker_1"] == "DOCTOR"


def test_결과는_그대로_JSON_으로_나간다():
    """열거형이나 날짜가 남아 있으면 서버가 응답을 만들다 깨진다."""
    result = analyze_chunks(CHUNKS, consult_date=dt.date(2026, 10, 2))

    assert json.loads(json.dumps(result, ensure_ascii=False)) == result


def test_전사가_비면_분석하지_않는다():
    with pytest.raises(ValueError, match="비어"):
        analyze_chunks([{"speaker": "speaker_1", "start_ms": 0, "end_ms": 10, "text": "  "}])


def test_보호자가_남긴_질문마다_결과를_낸다():
    result = analyze_chunks(
        CHUNKS, consult_date=dt.date(2026, 10, 2), questions={"q1": "약은 언제 먹어야 하나요"}
    )

    (question,) = result["registered_questions"]
    assert question["question_id"] == "q1"
    assert question["state"] in {"CONFIRMED", "LIKELY", "UNCONFIRMED"}


def test_질문을_주지_않으면_질문_결과는_비어_있다():
    assert analyze_chunks(CHUNKS)["registered_questions"] == []
