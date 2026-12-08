"""요약본: 의사 말을 "앞말 - 뒷말" 낱말로 줄인다."""

import datetime as dt

import pytest

from voice_ai.models import Role, Utterance
from voice_ai.summary import build_summary, digits

DRUGS = frozenset(
    {"암로디핀", "혈압약", "항생제", "시럽", "해열제", "소염진통제", "진통제", "인슐린", "메트포르민", "자누비아"}
)
TESTS = frozenset({"혈압", "당화혈색소", "비타민B12", "피검사"})
CONDITIONS = frozenset({"중이염", "두통", "감기", "편두통", "염증"})


def _summary(*lines: str) -> list[tuple[str, str, str]]:
    utterances = [Utterance("D", i * 5000, i * 5000 + 4000, line) for i, line in enumerate(lines)]
    items = build_summary(
        utterances,
        {"D": Role.DOCTOR},
        drug_terms=DRUGS,
        test_terms=TESTS,
        condition_terms=CONDITIONS,
        consult_date=dt.date(2026, 12, 8),
    )
    return [(item.kind, item.label, item.value) for item in items]


@pytest.mark.parametrize(
    "spoken, written",
    [
        ("하루 한 번 한 알", "하루 1번 1알"),
        ("일주일 뒤", "1주 뒤"),
        ("석 달 치", "3달 치"),
        ("하루에 하나씩", "하루에 1개씩"),
        ("드세요", "드세요"),
    ],
)
def test_숫자는_아라비아_숫자로_적는다(spoken, written):
    assert digits(spoken) == written


def test_처방_기간은_약_뒤에_기간으로():
    assert ("duration", "약", "5일") in _summary("약은 5일 치 드릴게요.")


def test_약_바뀜은_용량과_방향으로():
    items = _summary("암로디핀을 5밀리에서 10밀리로 올리겠습니다.")
    assert ("change", "암로디핀", "5밀리 → 10밀리 올림") in items


def test_조건으로_말한_약_바꿈은_바뀐_것이_아니다():
    items = _summary("위가 쓰리면 바로 말씀하세요.", "그럼 약을 바꿔 드릴게요.")
    assert not [i for i in items if i[0] == "change"]
    assert ("caution", "바로 연락", "위가 쓰리면") in items


def test_새_약을_안_쓴다는_말은_바뀜이_아니다():
    assert not [i for i in _summary("이번에는 새 약을 쓰지 않겠습니다.") if i[0] == "change"]


def test_복용법은_약마다_낱말로():
    items = _summary("메트포르민은 아침 저녁 식후에 한 알씩, 자누비아는 아침에 한 알만 드세요.")
    assert ("how", "메트포르민", "아침 · 저녁 · 식후 · 1알") in items
    assert ("how", "자누비아", "아침 · 1알") in items


def test_제형은_약_이름에_붙인다():
    items = _summary("항생제 시럽을 하루 세 번 식후에 먹이세요.")
    assert ("medication", "약", "항생제 시럽") in items
    assert ("medication", "약", "시럽") not in items


def test_먹지_않는다고_한_약은_올리지_않는다():
    items = _summary("인슐린은 지금 생각하지 않으셔도 돼요.", "메트포르민은 그대로 드세요.")
    assert ("medication", "약", "메트포르민") in items
    assert not [i for i in items if i[2] == "인슐린"]


def test_상한은_복용법이_아니라_주의다():
    items = _summary("진통제는 아플 때 한 알 드세요.", "하루에 두 알 넘게는 드시지 마시고요.")
    assert ("caution", "최대", "하루 2알") in items
    assert ("how", "진통제", "2알") not in items


def test_지난번에_드신_기간은_이번_처방이_아니다():
    assert not [i for i in _summary("지난번에도 약을 한 달분 드셨었죠.") if i[0] == "duration"]


def test_생활_지도는_대상과_할_일로():
    items = _summary(
        "국물 음식은 좀 줄이시고, 하루 30분 정도 걷기를 하세요.",
        "술은 되도록 끊으시는 게 좋겠습니다.",
        "무거운 거 들지 마시고, 오래 앉아 있지 마세요.",
        "커피는 하루 한 잔 정도로 줄이시고요.",
        "귀에 물 들어가지 않게만 해 주세요.",
    )
    for expected in [
        ("lifestyle", "국물 음식", "줄이기"),
        ("lifestyle", "걷기", "하루 30분"),
        ("lifestyle", "술", "끊기"),
        ("lifestyle", "무거운 거 들기", "하지 않기"),
        ("lifestyle", "오래 앉아 있기", "하지 않기"),
        ("lifestyle", "커피", "하루 1잔으로 줄이기"),
        ("lifestyle", "귀에 물 들어가기", "하지 않기"),
    ]:
        assert expected in items


def test_약을_쓴_뒤에_생길_일만_부작용이다():
    items = _summary("소염진통제는 2주만 드세요.", "오래 드시면 속이 쓰릴 수 있어요.")
    assert ("caution", "부작용", "오래 드시면 속이 쓰릴 수 있음") in items
    items = _summary("약은 지금처럼 드세요.", "살이 빠지면 수치도 좋아질 수 있습니다.")
    assert not [i for i in items if i[1] == "부작용"]


def test_진단은_판단하는_말이_붙은_병명만():
    items = _summary("급성 중이염입니다.", "두통 일지 써 오셨네요.", "보통은 감기 끝에 오는 경우가 많아요.")
    assert ("diagnosis", "진단", "중이염") in items
    assert not [i for i in items if i[0] == "diagnosis" and i[2] in ("두통", "감기")]


def test_다른_마디의_판단은_병명에_붙이지_않는다():
    items = _summary("위 입구 쪽에 염증이 있고, 식도 아래가 조금 헐어 있어요.")
    assert not [i for i in items if i[0] == "diagnosis"]


def test_수치는_지금_값과_기준을_가른다():
    items = _summary(
        "당화혈색소가 7.8이에요. 석 달 전에는 7.2였으니까 좀 올랐습니다.",
        "혈압은 138에 86이네요. 목표가 130 아래니까 아직 조금 높습니다.",
    )
    assert ("test", "당화혈색소", "7.8 · 3달 전 7.2") in items
    assert ("test", "혈압", "138/86 · 목표 130") in items


def test_검사_이름의_숫자는_수치가_아니다():
    items = _summary("비타민 B12 수치는 지난번에 정상이었어요.")
    assert not [i for i in items if i[0] == "test"]


def test_해_올_일과_다음_진료():
    items = _summary("집에서 아침저녁으로 혈압 재셔서 수첩에 적어 오세요.", "다음 진료는 4주 뒤에 뵙겠습니다.")
    assert ("homework", "혈압", "재서 적어 오기") in items
    assert ("next_visit", "다음 진료", "4주 뒤") in items


def test_날짜를_말하면_날짜로_근거와_함께():
    utterances = [Utterance("D", 61000, 64000, "다음 달 15일에 다시 오셔서 확인하겠습니다.")]
    items = build_summary(utterances, {"D": Role.DOCTOR}, consult_date=dt.date(2026, 12, 8))
    visit = next(item for item in items if item.kind == "next_visit")
    assert (visit.value, visit.date) == ("1월 15일", "2027-01-15")
    assert visit.at_ms == 61000 and "15일" in visit.quote


def test_의사가_아닌_사람_말은_담지_않는다():
    utterances = [Utterance("P", 0, 3000, "술은 끊으셔야 한대요.")]
    assert build_summary(utterances, {"P": Role.PATIENT}) == []
