"""처방 기간과 복용 시점을 문장에서 찾는다.

리포트 발췌(report)와 값 추출(facts)이 같은 규칙을 봐야 한다. 따로 두었더니
한쪽만 고쳐져서, 발췌에는 잡힌 처방이 값으로는 비는 일이 생겼다.

기간은 숫자만 봐서는 가를 수 없다. "일주일"은 처방 기간일 수도 있고
("일주일 치 드릴게요") 그동안 앓은 날수일 수도 있다("일주일 동안 놔뒀는데").
분·치가 붙었거나 약을 주고 쓰라는 말이 같은 문장에 있을 때만 처방으로 본다.
"""

from __future__ import annotations

import re

from .schedule import mask_dates

# 약을 주거나 쓰라고 하는 말. 의사만 이렇게 말한다.
GIVING = re.compile(
    r"드릴게|드릴께|드리겠|드려\s*볼|드렸|드립니다|처방"
    r"|드세요|드시고|드시면|드셔|드십시오|복용|먹어\s*보|먹어\s*봅|써\s*보|써\s*봅"
    r"|뿌리세|뿌리시|바르세|바르시|넣으세|넣으시|쓰세요|쓰시|쓰셔"
    # 아이에게 먹이라는 말. "안 먹이고 일주일 뒀는데"는 보호자가 말한 경과라 받지 않는다.
    r"|먹이세|먹이시|먹이셔|먹여야|먹여\s*주"
)

# 자기 전. 의사는 환자를 높여 "주무시기 전"이라 하고 사이에 "1시간", "30분"이 낀다.
BEFORE_SLEEP = (
    r"(?:자기|잠자기|잠들기|주무시기|취침)\s*(?:(?:(?:\d+|한|두|세)\s*시간|\d+\s*분)\s*)?전"
)

# "6시간마다", "네 시간 간격으로"
INTERVAL = r"(?:\d+|한|두|세|네|여섯|여덟)\s*시간\s*(?:마다|간격)"

# "석 달", "넉 달"은 달 앞에서만 쓰는 수다.
_COUNT = r"(?:\d+|한|두|세|석|네|넉|다섯|여섯|열)"

# 달·주 단위. 한자어 수는 주일·개월에만 받는다. "이 주", "사 주"는 다른 뜻이 있다.
_SPAN = re.compile(
    rf"(?:{_COUNT}\s*(?:달|개월|주일|주)|(?<![가-힣])(?:일|이|삼|사|오|육)\s*(?:주일|개월))"
    r"\s*(분|치|씩)?(?!\s*(?:뒤|후))"
)

# 지나간 시간. "두 달 전부터", "일주일째", "사흘 만에"는 약을 주는 말이 같이
# 있어도 처방 기간이 아니다("두 달 전에 드린 약").
_PAST = re.compile(r"\s*(?:정도\s*|쯤\s*)?(?:전|째|만에|됐|되었|지났|지나)")

# 날수. "일"은 관형사 뒤의 의존명사이기도 해서("불편한 일이") 숫자가 붙은
# 것만 본다. 뒤·후·전이 붙으면 기간이 아니고, 횟수가 붙으면 "1일 3회"다.
_NOT_A_COURSE = r"(?!\s*(?:뒤|후|전|째|만에|(?:\d+|한|두|세|네)\s*(?:회|번|알|정)))"
_DIGIT_DAYS = re.compile(rf"(?<![\d가-힣])(\d+)\s*일(\s*(?:분|치))?{_NOT_A_COURSE}")

# 전사가 "5일"을 "오일"로 적는다. 기름(오일)과 글자가 같으므로 약 이야기를
# 하는 문장에서만 날수로 읽는다.
_SINO = {"삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "십": 10}
_SINO_DAYS = re.compile(rf"(?<![가-힣])([{''.join(_SINO)}])\s*일(\s*(?:분|치))?{_NOT_A_COURSE}")
_ABOUT_MEDICINE = re.compile(r"약|처방")

_NATIVE_DAYS = re.compile(r"(이틀|사흘|나흘|닷새|엿새|이레|열흘)(\s*(?:분|치))?(?!\s*(?:뒤|후|전|째|만에))")


def _tidy(text: str) -> str:
    return " ".join(text.split())


def durations(sentence: str) -> list[str]:
    """문장에서 처방 기간으로 읽을 수 있는 값을 나온 순서대로 돌려준다.

    날짜("10월 20일")는 먼저 지운다. 20일이 처방 기간으로 잡히던 자리다.
    """
    text = mask_dates(sentence)
    giving = bool(GIVING.search(text))
    found: list[tuple[int, str]] = []

    for match in _SPAN.finditer(text):
        if _PAST.match(text, match.end()):
            continue
        # "두 달분"은 그것만으로 처방이다. 단위가 없으면 약을 주는 말이 있어야
        # 한다. "일주일 동안 놔뒀는데"는 보호자가 말한 경과다.
        if match.group(1) or giving:
            found.append((match.start(), _tidy(match.group())))

    for match in _DIGIT_DAYS.finditer(text):
        # "30일분"은 그것만으로 처방이다. 단위가 없으면 약을 주는 말이 있어야 한다.
        if match.group(2) or giving:
            found.append((match.start(), _tidy(match.group())))

    if giving and _ABOUT_MEDICINE.search(text):
        for match in _SINO_DAYS.finditer(text):
            suffix = _tidy(match.group(2) or "")
            found.append((match.start(), f"{_SINO[match.group(1)]}일{suffix}"))

    for match in _NATIVE_DAYS.finditer(text):
        if match.group(2) or giving:
            found.append((match.start(), _tidy(match.group())))

    return [value for _, value in sorted(found)]
