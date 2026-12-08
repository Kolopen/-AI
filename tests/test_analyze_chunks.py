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


def test_의사를_못_찾으면_문장마다_다시_갈라_리포트를_건진다():
    """화자분리가 의사와 보호자를 한 사람으로 묶으면 의사가 없는 것으로 나오고 리포트가 빈다."""
    merged = [
        {"speaker": "speaker_00", "start_ms": 0, "end_ms": 4000, "raw_text": "아이가 어제부터 귀가 아프다고 해요."},
        {"speaker": "speaker_00", "start_ms": 4000, "end_ms": 9000, "raw_text": "오른쪽 고막이 부어 있네요. 급성 중이염입니다."},
        {"speaker": "speaker_00", "start_ms": 9000, "end_ms": 14000, "raw_text": "항생제는 7일 치 드릴게요. 하루 세 번 식후에 먹이세요."},
        {"speaker": "speaker_01", "start_ms": 14000, "end_ms": 16000, "raw_text": "네 알겠습니다."},
        {"speaker": "speaker_01", "start_ms": 16000, "end_ms": 18000, "raw_text": "감사합니다 수고하세요."},
    ]

    result = analyze_chunks(merged, department="이비인후과", consult_date=dt.date(2026, 12, 8))

    assert "7일 치 드릴게요" in result["report_draft"]["medication_notes"]
    assert result["operations"]["counts"].get("doctor_not_found") == 1


def test_문장_단위로_내려가도_두_모델을_맞댄다():
    """화자분리가 한 사람만 내놓은 녹음에서도 숫자가 엇갈린 자리를 알려야 한다."""
    one = [
        {"speaker": "speaker_00", "start_ms": 0, "end_ms": 5000, "raw_text": "콜레스테롤이 216이니까 조금 높습니다."},
        {"speaker": "speaker_00", "start_ms": 5000, "end_ms": 9000, "raw_text": "네 알겠습니다."},
    ]
    other = [
        {"speaker": "speaker_00", "start_ms": 0, "end_ms": 5000, "raw_text": "콜레스테롤이 260이니까 조금 높습니다."},
        {"speaker": "speaker_00", "start_ms": 5000, "end_ms": 9000, "raw_text": "네 알겠습니다."},
    ]

    result = analyze_chunks(one, compare_chunks=other, department="내과", consult_date=dt.date(2026, 12, 8))

    assert result["operations"]["counts"].get("number_disagreement") == 1


def test_화자분리가_뭉치면_종류_이름을_남긴다():
    """보들 서버는 이 이름을 보고 매니저에게 "더 꼼꼼히 확인" 표시를 띄운다."""
    one = [
        {"speaker": "speaker_00", "start_ms": 0, "end_ms": 5000, "raw_text": "콜레스테롤이 216이니까 조금 높습니다."},
        {"speaker": "speaker_00", "start_ms": 5000, "end_ms": 9000, "raw_text": "네 알겠습니다."},
    ]

    result = analyze_chunks(one, department="내과", consult_date=dt.date(2026, 12, 8))

    assert result["operations"]["counts"].get("diarization_collapsed") == 1
