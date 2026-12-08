"""리포트 초안 발췌.

`bodeul.session_reports` 컬럼을 원문 발췌로 채운다. 내용은 합성이지만 말투와
표현은 실제 진료 녹음에서 나온 그대로다.
"""

import datetime as dt

from voice_ai.models import Role, Utterance
from voice_ai.report import build_report_draft

DRUG_TERMS = frozenset({"간보호제"})

ROLES = {"D": Role.DOCTOR, "P": Role.PATIENT}

CONSULTATION = [
    Utterance("D", 0, 12_000, "콜레스테롤이 200이 정상인데 216이니까 약간 높습니다. 간 수치도 좀 높죠."),
    Utterance("P", 12_000, 14_000, "요즘 많이 안 먹기는 해요."),
    Utterance("D", 14_000, 26_000, "지방간 때문에 그럴 가능성이 제일 높습니다. 간 보호제를 매일 하루에 하나씩 드시면 됩니다."),
    Utterance("D", 26_000, 35_000, "두 달 분 드렸으니까 잘 챙겨 드시고요. 세 달 뒤에 재검사 한번 하시죠."),
]


def draft():
    return build_report_draft(CONSULTATION, ROLES, drug_terms=DRUG_TERMS)


def test_extracts_findings_with_timestamps():
    notes = draft().treatment_notes

    assert "콜레스테롤이 200이 정상인데" in notes
    # 원문 구간으로 되짚을 수 있어야 한다.
    assert "[00:00]" in notes


def test_finds_medication_name_from_dictionary():
    assert draft().medication_name == "간보호제"


def test_extracts_dosing_schedule():
    assert "매일 하루에 하나씩" in draft().medication_schedule_note


def test_extracts_prescription_duration():
    assert "두 달 분" in draft().medication_notes


def test_extracts_next_visit():
    note = draft().next_visit_note

    assert "세 달 뒤에 재검사" in note
    assert "[00:26]" in note


def test_patient_speech_is_never_quoted():
    """환자 발언이 의사 소견으로 섞여 들어가면 안 된다."""
    result = draft()
    everything = " ".join(
        [
            result.treatment_notes,
            result.medication_notes,
            result.medication_schedule_note,
            result.next_visit_note,
        ]
    )

    assert "요즘 많이 안 먹기는" not in everything


def test_summary_is_left_for_a_person():
    """자연어 생성이 필요한 유일한 항목이라 비워 둔다."""
    assert draft().summary == ""


# SenseVoice 한국어 출력에는 마침표가 거의 붙지 않는다. 실제 전사에서 가져온 모양이다.
UNPUNCTUATED = (
    "그때도 약을 두 달 드셨었잖아요 근데 두 달만 딱 드시니까 "
    "아직 완전히 좋아지진 않았고 지방간이 회복되는 게 중요할 것 같고요 "
    "그거를 매일 하루에 하나씩 드시면 되니까 빨리 내려갈 것 같긴 해요"
)


def test_clauses_are_split_without_punctuation():
    """마침표가 없으면 구간 하나가 통째로 한 문장이 되어 리포트를 못 쓰게 만든다."""
    from voice_ai.roles import split_sentences

    clauses = split_sentences(UNPUNCTUATED)

    assert len(clauses) > 1
    assert any("매일 하루에 하나씩" in c for c in clauses)
    # 한 절이 문단 전체를 품으면 안 된다.
    assert all(len(c) < 70 for c in clauses)


def test_report_fields_stay_short_without_punctuation():
    unpunctuated = [Utterance("D", 0, 30_000, UNPUNCTUATED)]

    result = build_report_draft(unpunctuated, ROLES, drug_terms=DRUG_TERMS)

    assert "매일 하루에 하나씩" in result.medication_schedule_note
    # 복용 방법란에 진료 설명이 통째로 딸려 오면 안 된다.
    assert "지방간이 회복되는" not in result.medication_schedule_note


def test_후속_예약_날짜를_값으로_뽑는다():
    utterances = [
        Utterance(speaker_tag="1", text="그럼 10월 20일날 오세요.", start_ms=65_000, end_ms=68_000),
    ]
    roles = {"1": Role.DOCTOR}
    draft = build_report_draft(utterances, roles, consult_date=dt.date(2026, 9, 30))
    assert draft.next_visit_at == "2026-10-20"
    # 근거 문장이 메모에 남아야 매니저가 확인할 수 있다.
    assert "10월 20일날 오세요" in draft.next_visit_note
    assert "[01:05]" in draft.next_visit_note


def test_진료일을_안_주면_날짜를_만들지_않는다():
    utterances = [
        Utterance(speaker_tag="1", text="10월 20일날 오세요.", start_ms=0, end_ms=3000),
    ]
    draft = build_report_draft(utterances, {"1": Role.DOCTOR})
    assert draft.next_visit_at is None


def test_기간만_말하면_날짜를_만들지_않는다():
    utterances = [
        Utterance(speaker_tag="1", text="두 달 뒤에 다시 오세요.", start_ms=0, end_ms=3000),
    ]
    draft = build_report_draft(utterances, {"1": Role.DOCTOR}, consult_date=dt.date(2026, 9, 30))
    assert draft.next_visit_at is None
    assert "두 달 뒤에 다시 오세요" in draft.next_visit_note


def test_예약_날짜는_처방_기간이_아니다():
    # "20일"이 20일치 처방으로 잡히던 자리다.
    utterances = [
        Utterance(speaker_tag="1", text="10월 20일날 오세요.", start_ms=0, end_ms=3000),
    ]
    draft = build_report_draft(utterances, {"1": Role.DOCTOR}, consult_date=dt.date(2026, 9, 30))
    assert draft.medication_notes == ""


def test_같은_문장의_처방_기간은_남는다():
    utterances = [
        Utterance(
            speaker_tag="1",
            text="두 달분 드릴 테니 10월 20일에 오세요.",
            start_ms=0,
            end_ms=3000,
        ),
    ]
    draft = build_report_draft(utterances, {"1": Role.DOCTOR}, consult_date=dt.date(2026, 9, 30))
    assert "두 달분" in draft.medication_notes
    assert draft.next_visit_at == "2026-10-20"


def test_관형사_뒤의_일은_처방_기간이_아니다():
    # "불편한 일이"의 "한 일"이 처방 기간으로 잡히던 자리다.
    utterances = [
        Utterance(speaker_tag="1", text="기억력 때문에 불편한 일이 있었나요?", start_ms=0, end_ms=3000),
    ]
    draft = build_report_draft(utterances, {"1": Role.DOCTOR})
    assert draft.medication_notes == ""


def test_검사_이름에_든_약_이름은_약품란에_넣지_않는다():
    utterances = [
        Utterance(
            speaker_tag="1",
            text="혈액검사에서 비타민 B12 수치가 정상 범위였습니다.",
            start_ms=0,
            end_ms=3000,
        ),
    ]
    draft = build_report_draft(
        utterances,
        {"1": Role.DOCTOR},
        drug_terms=frozenset({"비타민"}),
        test_terms=frozenset({"비타민B12", "혈액검사"}),
    )
    assert draft.medication_name == ""


def test_한자어로_말한_간격도_다음_방문이다():
    """전사가 "4주 뒤에"를 "사주 뒤에"로 내놓는다."""
    draft = build_report_draft(
        [Utterance("D", 113_000, 117_000, "사주 뒤에 보겠습니다 재진 날짜를 확인해 주세요")],
        {"D": Role.DOCTOR},
    )

    assert "사주 뒤에" in draft.next_visit_note


def test_수치로_말한_약은_리포트에_올라가지_않는다():
    draft = build_report_draft(
        [Utterance("D", 0, 9_000, "지난번 혈액검사에서 비타민이 기십 이 점수치가 정상범이었습니다")],
        {"D": Role.DOCTOR},
        drug_terms=frozenset({"비타민"}),
        test_terms=frozenset({"비타민B12", "혈액검사"}),
    )

    assert draft.medication_name == ""


def test_숫자_없는_진료_결론도_담는다():
    """실제 녹음에서 진료의 결론이 통째로 빠졌다. 숫자가 없어서였다."""
    draft = build_report_draft(
        [
            Utterance("D", 97_000, 107_000,
                      "오늘은 기억력에 대한 약을 처방하지 않겠습니다 검사 결과를 확인한 뒤 치료 방향을 논의하겠습니다"),
            Utterance("D", 90_000, 95_000, "오늘은 MRI를 예약하고 결과를 보고 추가로 설명 드리겠습니다"),
            Utterance("D", 60_000, 66_000, "점수 하나만으로 치매라고 진단하지는 않습니다"),
        ],
        {"D": Role.DOCTOR},
    )

    notes = draft.treatment_notes
    assert "처방하지 않겠습니다" in notes
    assert "예약하고" in notes
    assert "진단하지는 않습니다" in notes


def test_같은_낱말로_묻는_질문은_담지_않는다():
    """"진단"만 보면 "치매 진단이 뭔가요"가 진료 내용으로 올라간다. 묻는 말은 어느 칸에도 넣지 않는다."""
    draft = build_report_draft(
        [
            Utterance("D", 1_000, 3_000, "치매 진단이 뭔가요?"),
            Utterance("D", 4_000, 6_000, "검사는 언제 받으셨나요"),
            Utterance("D", 7_000, 9_000, "약 드시고 불편한 점은 없으셨어요?"),
        ],
        {"D": Role.DOCTOR},
    )

    everything = " ".join(v for v in vars(draft).values() if isinstance(v, str))
    assert "진단이 뭔가요" not in everything
    assert "언제 받으셨나요" not in everything
    assert "불편한 점은 없으셨어요" not in everything


ENT_CONDITIONS = frozenset({"중이염", "인후염", "편도염", "기침"})


def test_쓰는_때를_말한_문장도_복용_주기다():
    """먹는 약이 아니면 "하루 한 번"이 아니라 "주무시기 전에 넣으시고"라고 한다."""
    draft = build_report_draft(
        [Utterance("D", 40_000, 45_000, "주무시기 30분 전에 한 방울씩 넣으시고요.")],
        {"D": Role.DOCTOR},
    )

    assert "주무시기 30분 전에" in draft.medication_schedule_note


def test_단위_없이_말한_처방_기간도_담는다():
    draft = build_report_draft(
        [
            Utterance("D", 30_000, 34_000, "약은 한 3일 드려볼까요?"),
            Utterance("D", 50_000, 53_000, "3일 약 같이 드릴게요."),
        ],
        {"D": Role.DOCTOR},
    )

    assert "약은 한 3일 드려볼까요" in draft.medication_notes
    assert "3일 약 같이 드릴게요" in draft.medication_notes


def test_앓은_날수는_처방_기간이_아니다():
    """화자분리가 보호자를 의사와 한 사람으로 묶으면 보호자 말이 여기까지 온다."""
    draft = build_report_draft(
        [Utterance("D", 2_000, 9_000, "약을 안 먹이고 한 일주일 동안 그냥 뒀는데 잘 안 낫는 것 같아요.")],
        {"D": Role.DOCTOR},
    )

    assert draft.medication_notes == ""


def test_수치_없이_병명으로_말한_판단도_소견이다():
    draft = build_report_draft(
        [
            Utterance("D", 20_000, 24_000, "귀가 원래 좀 중이염이 있어요."),
            Utterance("D", 25_000, 30_000, "편도염보다는 인후염이 가깝고요."),
        ],
        {"D": Role.DOCTOR},
        condition_terms=ENT_CONDITIONS,
    )

    assert "중이염이 있어요" in draft.treatment_notes
    assert "인후염이 가깝고요" in draft.treatment_notes


def test_병명이_들어_있어도_묻는_말은_소견이_아니다():
    """병명이 나와도 묻는 말은 담지 않는다. 약을 알려 주는 말과 생활 지도는 진료 내용이다.

    예전에는 판단 꼴("~이 있어요")만 골라 담아서 "물을 자주 드세요" 같은 생활 지도가
    통째로 빠졌다. 지금은 묻는 말과 인사만 버리고 나머지 의사 말은 담는다.
    """
    draft = build_report_draft(
        [
            Utterance("D", 5_000, 8_000, "전에 중이염이 있었나요?"),
            Utterance("D", 40_000, 43_000, "이건 기침약입니다."),
            Utterance("D", 44_000, 47_000, "기침 나면 물을 자주 드세요."),
        ],
        {"D": Role.DOCTOR},
        condition_terms=ENT_CONDITIONS,
    )

    assert "중이염이 있었나요" not in draft.treatment_notes
    assert "이건 기침약입니다" in draft.treatment_notes
    assert "물을 자주 드세요" in draft.treatment_notes


def _doctor(*lines: str):
    return build_report_draft(
        [Utterance("D", i * 5_000, i * 5_000 + 4_000, line) for i, line in enumerate(lines)],
        {"D": Role.DOCTOR},
        drug_terms=frozenset({"소염진통제", "진통제", "혈압약", "인공눈물"}),
        consult_date=dt.date(2026, 12, 8),
    )


def test_고르지_않은_소견도_진료_내용에_담는다():
    """진료과마다 소견을 말하는 꼴이 달라서 골라 담으면 처음 보는 진료에서 빠진다."""
    draft = _doctor("오른쪽 고막이 빨갛게 부어 있네요.", "연골이 좀 닳아 있어요.", "왼쪽은 괜찮아요.")

    for said in ("고막이 빨갛게 부어 있네요", "연골이 좀 닳아 있어요", "왼쪽은 괜찮아요"):
        assert said in draft.treatment_notes


def test_인사와_맞장구와_진찰_중_지시는_담지_않는다():
    draft = _doctor(
        "어서 오세요.", "네, 알겠습니다.", "아, 소리 내 보세요.", "귀를 볼게요.",
        "지난번에 피검사하신 거 결과 나왔어요.", "숨을 크게 쉬어 보세요.",
        # 수납 창구와 결제기 소리가 의사 말로 묶여 들어오는 일이 있다.
        "결제가 완료되었습니다.", "카드를 제거해 주십시오.", "14,300원입니다.",
    )

    assert draft.treatment_notes == ""


def test_생활_지도는_진료_내용에_담는다():
    draft = _doctor("국물 음식은 좀 줄이시고, 하루 30분 정도 걷기를 하세요.", "식후에 20분 걸으시면 혈당 내리는 데 도움이 됩니다.")

    assert "국물 음식은 좀 줄이시고" in draft.treatment_notes
    # 때를 말해도 약 이야기가 아니면 복용 방법이 아니다.
    assert "식후에 20분 걸으시면" in draft.treatment_notes
    assert draft.medication_schedule_note == ""


def test_약이_나와도_치료_계획은_진료_내용이고_주의는_복약_메모다():
    draft = _doctor(
        "지금은 수술할 단계는 아니고 약하고 운동으로 먼저 해 보죠.",
        "오늘은 기억력에 대한 새 약을 처방하지 않겠습니다.",
        "임의로 용량을 바꾸지는 마세요.",
        "위가 쓰리면 바로 말씀하세요.",
    )

    assert "약하고 운동으로 먼저 해 보죠" in draft.treatment_notes
    # 새 약이 없다는 것도 약이 어떻게 됐는지에 대한 답이다.
    assert "새 약을 처방하지 않겠습니다" in draft.medication_change_summary
    assert "임의로 용량을 바꾸지는 마세요" in draft.medication_notes


def test_약_이름이_앞_문장에_있어도_복용_방법이다():
    """실제 녹음: "간 보호제 있잖아요. 그거를 매일 하루에 하나씩만 드시면 되니까"."""
    draft = _doctor("혈압약 있잖아요.", "그거를 매일 아침에 드시면 됩니다.")

    assert "매일 아침에 드시면" in draft.medication_schedule_note


def test_약이_바뀌는_말은_변경_내용에_담는다():
    draft = _doctor("지금 드시는 혈압약을 5밀리에서 10밀리로 올리겠습니다.", "체중을 조금 줄이시면 좋겠습니다.")

    assert "5밀리에서 10밀리로 올리겠습니다" in draft.medication_change_summary
    assert "체중을" not in draft.medication_change_summary


def test_집에서_해_올_일은_다음_방문_메모다():
    draft = _doctor("두통 일지 써 오셨네요.", "집에서 아침저녁으로 혈압 재셔서 수첩에 적어 오세요.")

    assert "수첩에 적어 오세요" in draft.next_visit_note
    # 써 온 것을 본 말은 해 올 일이 아니다.
    assert "써 오셨네요" not in draft.next_visit_note


def test_오셔서라고_해도_예약_날짜다():
    draft = _doctor("다음 달 15일에 다시 오셔서 각막 상처 확인하겠습니다.")

    assert draft.next_visit_at == "2027-01-15"


def test_긴_약_이름에_든_짧은_약_이름은_따로_올리지_않는다():
    draft = _doctor("소염진통제는 하루 두 번 식후에 드세요.")

    assert draft.medication_name == "소염진통제"


def test_아이에게_먹이라는_처방_기간도_담는다():
    draft = _doctor("항생제는 증상이 좋아져도 7일 동안 끝까지 먹여야 해요.")

    assert "7일 동안 끝까지 먹여야" in draft.medication_notes
