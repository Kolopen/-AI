"""처방 기간을 가르는 규칙.

문장은 합성이다. 실제 진료에서 리포트가 비었던 꼴을 본떴다. 의사는 기간을
"5일분"이라고만 하지 않고 "약은 한 5일 드려볼까요"라고 말하며, 보호자는 같은
낱말로 그동안 앓은 날수를 말한다.
"""

import pytest

from voice_ai.prescription import durations
from voice_ai.roles import Role, sentence_role


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("약은 한 3일 드려볼까요", ["3일"]),
        ("7일 약 같이 드릴게요", ["7일"]),
        ("30일분 처방해 드리겠습니다", ["30일분"]),
        ("사흘 치 드릴게요", ["사흘 치"]),
        ("두 달 분 드렸으니까 잘 챙겨 드시고요", ["두 달 분"]),
        ("이주일 동안 아침저녁으로 드세요", ["이주일"]),
        ("일단 한 달 먹어 봅시다", ["한 달"]),
    ],
)
def test_약을_주는_말과_함께_나온_기간은_처방이다(sentence, expected):
    assert durations(sentence) == expected


def test_한글로_적힌_날수도_약_이야기면_숫자로_읽는다():
    """전사가 "5일"을 "오일"로 적는다."""
    assert durations("오일 약 같이 드릴게요") == ["5일"]
    assert durations("약은 한 칠일 드려볼까요") == ["7일"]


@pytest.mark.parametrize(
    "sentence",
    [
        "올리브 오일 드시면 좋습니다",
        "오일 마사지는 받지 마세요",
    ],
)
def test_기름은_날수가_아니다(sentence):
    assert durations(sentence) == []


@pytest.mark.parametrize(
    "sentence",
    [
        # 그동안 앓은 날수
        "한 일주일 동안 그냥 뒀는데 잘 안 낫는 것 같아요",
        "한 일주일 그냥 뒀더니 더 심해졌어요",
        "두 달 전부터 귀가 먹먹했어요",
        "기침한 지 이주일째예요",
        "사흘 만에 다시 열이 났어요",
        # 다음 방문까지의 간격
        "3일 뒤에 오시면 약 드릴게요",
        "4주 뒤에 보겠습니다",
        # 날짜와 횟수
        "10월 20일에 오시면 약 드릴게요",
        "1일 3회 식후에 드세요",
        # 약을 주는 말이 없는 날수
        "5일 쉬었어요",
    ],
)
def test_처방이_아닌_기간은_빼놓는다(sentence):
    assert durations(sentence) == []


def test_약을_주겠다는_말은_의사의_말이다():
    assert sentence_role("약은 한 3일 드려볼까요")[0] is Role.DOCTOR
    assert sentence_role("연고 같이 드릴게요")[0] is Role.DOCTOR


def test_전해_주겠다는_말은_약을_주는_말이_아니다():
    assert sentence_role("약 봉투는 보호자분께 전달드릴게요")[0] is not Role.DOCTOR
    assert sentence_role("약국 위치는 제가 안내해 드릴게요")[0] is not Role.DOCTOR
