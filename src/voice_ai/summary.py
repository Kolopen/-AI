"""요약본: 리포트 초안을 화면에 그릴 낱말로 줄인다.

초안(`report_draft`)은 의사 문장을 그대로 옮긴다. 근거로는 좋지만 매니저가 훑어보기에는
길다. 요약본은 문장마다 "앞말 - 뒷말" 한 쌍으로 줄인다.

    "약은 5일 치 드릴게요."                  → 처방 기간   약 - 5일
    "술은 되도록 끊으시는 게 좋겠습니다."    → 생활        술 - 끊기
    "다음 진료는 4주 뒤에 뵙겠습니다."       → 다음 진료   다음 진료 - 4주 뒤

화면은 이 낱말을 보고 그림(약 카드, 생활 지도 아이콘 등)을 그린다.

**지어내지 않는다.** 앞말과 뒷말의 낱말은 원문에서 가져온다. 우리가 붙이는 것은
"줄이기", "피하기", "하지 않기" 같은 정해진 이름표와 숫자 표기("한 번" → "1번")뿐이다.
항목마다 근거 문장과 시각을 달아, 매니저가 누르면 원문을 볼 수 있게 한다.

**못 읽으면 넣지 않는다.** 요약본에서 빠진 말은 초안에 남아 있다. 요약본에 틀린 낱말이
오르는 것이 빠지는 것보다 나쁘다. 매니저는 요약본을 보고 판단하기 때문이다.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from .models import Role, Utterance
from .prescription import BEFORE_SLEEP, GIVING, durations
from .report import (
    NOT_TAKING,
    Routed,
    _APPLY,
    _CHANGE,
    _HOMEWORK,
    _MEDICINE,
    is_question,
    route,
)
from .schedule import mask_dates

# 항목 종류. 화면은 이 순서로 묶어 보여 준다.
KINDS = (
    "diagnosis",   # 진단        진단 - 중이염
    "normal",      # 이상 없음   왼쪽 - 이상 없음
    "test",        # 검사 수치   혈압 - 138/86 · 목표 130
    "medication",  # 약          약 - 암로디핀
    "change",      # 약 바뀜     암로디핀 - 5밀리 → 10밀리 올림
    "how",         # 복용법      암로디핀 - 하루 1번 · 아침 · 식후 · 1알
    "duration",    # 처방 기간   약 - 4주
    "caution",     # 주의        바로 연락 - 위가 쓰리면
    "lifestyle",   # 생활 지도   술 - 끊기
    "homework",    # 해 올 일    혈압 - 재서 적어 오기
    "next_visit",  # 다음 진료   다음 진료 - 4주 뒤
)


@dataclass
class SummaryItem:
    kind: str
    label: str
    value: str
    at_ms: int
    # 근거 문장. 매니저가 눌러 원문을 확인한다.
    quote: str
    # 다음 진료 날짜를 말했을 때만. `next_visit_at` 과 같은 값이다.
    date: str | None = None


# ---------------------------------------------------------------- 숫자 표기

_NATIVE = {
    "한": 1, "두": 2, "세": 3, "석": 3, "네": 4, "넉": 4, "다섯": 5, "여섯": 6,
    "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
}
_COUNTER = r"(?:번|알|개|정|캡슐|회|달|시간|잔|포|방울|봉|끼|주일|주|살)"
_NATIVE_NUMBER = re.compile(
    rf"(?<![가-힣])(다섯|여섯|일곱|여덟|아홉|한|두|세|석|네|넉|열)\s*({_COUNTER})"
)
_UNIT_GAP = re.compile(r"(\d)\s+(번|알|개|정|캡슐|회|달|개월|시간|잔|포|방울|봉|끼|주|일|분|도|밀리|mg)")


def digits(text: str) -> str:
    """한글 수를 숫자로 적는다. "하루 한 번 한 알" → "하루 1번 1알", "일주일" → "1주"."""
    text = re.sub(r"(?<![가-힣])일\s*주일", "1주", text)
    text = re.sub(r"(?<![가-힣])이\s*주일", "2주", text)
    text = re.sub(r"(?<![가-힣])하나(?=씩|만|\s|$)", "1개", text)
    text = _NATIVE_NUMBER.sub(lambda m: f"{_NATIVE[m.group(1)]}{m.group(2)}", text)
    text = text.replace("주일", "주")
    text = _UNIT_GAP.sub(r"\1\2", text)
    return " ".join(text.split())


# ---------------------------------------------------------------- 문장 쪼개기

# 한 문장에 지시가 둘 이상 들어 있다. "국물 음식은 좀 줄이시고, 하루 30분 정도 걷기를 하세요."
# 높임 연결("~시고")에서 가른다. "맵고", "떡이나 빵,"처럼 명사를 잇는 자리는 가르지 않는다.
# 약 이름이 주제로 새로 나오는 쉼표에서도 가른다. "메트포르민은 아침 저녁에, 자누비아는 아침에".
_CLAUSE_BREAK = re.compile(r"(?<=시고)\s*,?\s+|(?<=마시고)\s*,?\s+|,\s+(?=[가-힣A-Za-z]+(?:은|는)\s)")
_LEAD = re.compile(r"^(?:그리고|그리고는|그럼|그러면|그래서|또|또한|우선|일단|네|예|아니요|아뇨)[,\s]+")


def clauses(sentence: str) -> list[str]:
    parts = [part.strip(" ,.") for part in _CLAUSE_BREAK.split(sentence)]
    return [_LEAD.sub("", part).strip() for part in parts if part.strip(" ,.")]


# ---------------------------------------------------------------- 약 이름

# 사전에 없는 약. "예방약", "위장약", "항생제". 앞에 한두 글자가 붙은 "~약", "~제"만 본다.
_GENERIC_DRUG = re.compile(
    r"([가-힣]{1,5}(?:약|제))(?=은|는|을|를|이|가|도|랑|하고|과|와|으로|로|\s|$|[.,])"
)
_NOT_DRUG = {"문제", "결제", "경제", "통제", "해제", "제제", "예약", "절약", "공약", "계약", "제약", "아니라", "치약"}
_FORMS = {"시럽", "알약", "가루약", "캡슐", "연고", "물약", "좌약", "스프레이", "파스", "점안액", "가글"}
_FAMILY = re.compile(r"([가-힣A-Za-z]{2,10})\s*계열")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def drugs_in(text: str, drug_terms: frozenset[str]) -> list[str]:
    """글에 나온 약 이름. 사전 것을 먼저 보고, 긴 이름에 들어 있는 짧은 이름은 뺀다."""
    compact = _compact(text)
    found: list[tuple[int, str]] = []
    for term in sorted(drug_terms, key=len, reverse=True):
        key = _compact(term)
        position = compact.find(key)
        if len(key) < 2 or position == -1:
            continue
        if any(key in _compact(other) for _, other in found):
            continue
        found.append((position, term))
    for match in _GENERIC_DRUG.finditer(text):
        word = match.group(1)
        if word in _NOT_DRUG or any(_compact(word) in _compact(other) or _compact(other) in _compact(word) for _, other in found):
            continue
        found.append((compact.find(_compact(word)), word))
    for match in _FAMILY.finditer(text):
        word = f"{match.group(1)} 계열"
        found.append((compact.find(_compact(match.group(1))), word))
    # "항생제 시럽"은 약 하나다. 제형 이름이 약 이름 바로 뒤에 붙으면 합친다.
    merged: list[tuple[int, str]] = []
    for position, name in sorted(found):
        if merged and name in _FORMS:
            before_at, before = merged[-1]
            if before_at + len(_compact(before)) == position:
                merged[-1] = (before_at, f"{before} {name}")
                continue
        merged.append((position, name))
    return [name for _, name in merged]


# ---------------------------------------------------------------- 복용법

_HOW: list[tuple[re.Pattern[str], object]] = [
    (re.compile(r"하루(?:에)?\s*(\d+)\s*(번|회)"), lambda m: f"하루 {m.group(1)}번"),
    (re.compile(r"(\d+)\s*시간에\s*(\d+)\s*번"), lambda m: f"{m.group(1)}시간에 {m.group(2)}번"),
    (re.compile(r"(\d+)\s*시간\s*(마다|간격)"), lambda m: f"{m.group(1)}시간{m.group(2)}"),
    (re.compile(r"식전\s*(\d+)\s*분"), lambda m: f"식전 {m.group(1)}분"),
    (re.compile(r"식후\s*(\d+)\s*분"), lambda m: f"식후 {m.group(1)}분"),
    (re.compile(r"식사\s*(?:직후|후|하시고)|식후(?!\s*\d)"), lambda m: "식후"),
    (re.compile(r"식사\s*전|식전(?!\s*\d)"), lambda m: "식전"),
    (re.compile(r"아침"), lambda m: "아침"),
    (re.compile(r"점심"), lambda m: "점심"),
    (re.compile(r"저녁"), lambda m: "저녁"),
    (re.compile(BEFORE_SLEEP), lambda m: digits(m.group()).replace("주무시기", "자기")),
    (re.compile(r"매일"), lambda m: "매일"),
    (re.compile(r"(\d+)\s*분\s*(?:정도\s*)?간격"), lambda m: f"{m.group(1)}분 간격"),
    (re.compile(r"필요할\s*때|아플\s*때|불편할\s*때|[가-힣]+\s*시작하자마자|[가-힣]+자마자"),
     lambda m: " ".join(m.group().split())),
    (re.compile(r"(?:[가-힣]+이\s*)?(\d+(?:\.\d+)?)\s*도\s*(?:넘으면|이상이면|넘을\s*때)"),
     lambda m: " ".join(m.group().split())),
    (re.compile(r"(\d+|반)\s*(알|정|캡슐|포|방울|봉|개)"), lambda m: f"{m.group(1)}{m.group(2)}"),
]


def how_tokens(clause: str) -> list[str]:
    text = digits(mask_dates(clause))
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for pattern, render in _HOW:
        for match in pattern.finditer(text):
            if any(start < match.end() and match.start() < end for start, end in taken):
                continue
            taken.append((match.start(), match.end()))
            found.append((match.start(), render(match)))
    tokens: list[str] = []
    for _, token in sorted(found):
        if token not in tokens:
            tokens.append(token)
    return tokens


# ---------------------------------------------------------------- 약 바뀜

_DOSE_STEP = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:밀리그램|밀리|미리|mg|알|정))\s*에서\s*(\d+(?:\.\d+)?\s*(?:밀리그램|밀리|미리|mg|알|정))\s*(?:으로|로)"
)
_DIRECTION = [
    (re.compile(r"올리|늘리"), "올림"),
    (re.compile(r"내리|줄이"), "줄임"),
    (re.compile(r"추가"), "추가"),
    (re.compile(r"빼|중단"), "중단"),
    (re.compile(r"바꾸|바꿔|변경|교체"), "바꿈"),
    (re.compile(r"그대로"), "그대로"),
    (re.compile(r"새\s*약"), "새로"),
]
# "위가 쓰리면 말씀하세요. 그럼 약을 바꿔 드릴게요"는 바뀐 것이 아니라 조건이다.
_PAST_COURSE = re.compile(r"셨었|셨던|셨잖|었잖|그때|지난번|저번|작년")
_REFUSED = re.compile(r"지\s*않|안\s*(?:하|드리|바꾸|늘리|올리)|없습니다|없어요")
_GENERIC_MEDICINE = re.compile(r"(?<![가-힣])약(?=은|는|을|를|도|이|\s)")
_CONDITIONAL = re.compile(r"^(?:그럼|그러면|그러면은|그땐|그때는)\s|(?:으면|하면|나면|이면)\s")


def change_value(clause: str) -> str | None:
    text = digits(clause)
    direction = next((word for pattern, word in _DIRECTION if pattern.search(text)), None)
    if direction is None:
        return None
    step = _DOSE_STEP.search(text)
    if step:
        return f"{_compact(step.group(1))} → {_compact(step.group(2))} {direction}"
    return direction


# ---------------------------------------------------------------- 주의

_LIMIT = re.compile(r"(하루(?:에)?\s*\d+\s*(?:알|번|회|정|개))\s*(?:넘게|이상)")
_CALL_IF = re.compile(
    r"^(.*?(?:으면|면|거나))\s*(?:바로\s*)?(?:말씀|연락|오세요|오셔야|오십시오|응급실|병원)"
)
_MAY_HAPPEN = re.compile(r"^(.*?(?:으면|면)\s.*?)\s*수\s*(?:도\s*)?있(?:어요|습니다|으니|거든요)")
_SELF_ADJUST = re.compile(r"임의로")
_USING = re.compile(r"(?:쓰|드시|드|먹|넣으|넣|바르|뿌리|맞으)(?:시)?면")

# ---------------------------------------------------------------- 생활 지도

_NEGATIVE = re.compile(r"^(.*?)\s*지(?:는|도)?\s*(?:마세요|마시고|마십시오|마셔야|말고|마시구요|마요)")
_NOT_LET = re.compile(r"^(.*?)\s*지\s*않(?:게|도록)")
_AVOID = re.compile(r"^(.*?)\s*피하(?:세요|시고|셔야|십시오|시는)")
_REDUCE = re.compile(
    r"^(.*?)(?:은|는|을|를|도)\s*(?:좀\s*|조금\s*|되도록\s*)?(?:(.+?)\s*(?:정도)?\s*로\s*)?줄이(?:시|셔|세요)"
)
_QUIT = re.compile(r"^(.*?)(?:은|는|을|를|도)\s*(?:되도록\s*|꼭\s*)?끊(?:으시|으셔|으세요)")
_WALK = re.compile(r"걸으세요|걸으시면|걸으시고|걸으셔야|걷기를?\s*하세요|걸어\s*(?:주세요|보세요)")
_EXERCISE = re.compile(r"^(.*?(?:운동|체조|스트레칭)[가-힣]*?)(?:을|를)?\s*하세요")
_REST = re.compile(r"^(.*?)\s*쉬(?:세요|시고|셔야)")
_SLEEP = re.compile(r"(?:잠|수면)(?:을|은|도)?\s+(.+?)\s*(?:주무시|자세요|자야)")
_AMOUNT = re.compile(
    r"하루\s*\d+\s*분|\d+(?:~\d+)?\s*분\s*마다|식후(?:에)?\s*\d+(?:~\d+)?\s*분|\d+\s*시간에\s*\d+\s*번|\d+(?:~\d+)?\s*분"
)
_PARTICLE_TAIL = re.compile(r"\s*(?:은|는|을|를|도|이|가|에는|에서는)$")


def _tidy_label(text: str) -> str:
    text = _LEAD.sub("", text.strip(" ,."))
    text = re.sub(r"부터는", "부터", text)
    text = re.sub(r"(?<![가-힣])(?:좀|조금|되도록|꼭|계속|가급적)\s+", "", text)
    return " ".join(_PARTICLE_TAIL.sub("", text).split())


def _clean(text: str) -> str:
    """앞의 이음말과 꾸밈말만 걷어 낸다. 끝 글자는 건드리지 않는다("들어가", "오를")."""
    text = _LEAD.sub("", text.strip(" ,."))
    text = re.sub(r"부터는", "부터", text)
    return re.sub(r"(?<![가-힣])(?:좀|조금|되도록|꼭|계속|가급적)\s+", "", text).strip()


def _nominal(stem: str) -> str:
    """"무거운 거 들" → "무거운 거 들기". 높임은 풀어서 쓴다(드시 → 먹, 주무시 → 자)."""
    stem = _clean(stem)
    stem = re.sub(r"드시고", "먹고", stem)
    stem = re.sub(r"드시$", "먹", stem)
    stem = re.sub(r"주무시$", "자", stem)
    stem = re.sub(r"(?:으시|시)$", "", stem)
    return f"{stem}기" if stem else ""


def _amount(text: str) -> str | None:
    match = _AMOUNT.search(text)
    if not match:
        return None
    return " ".join(re.sub(r"^식후에", "식후", match.group()).split())


def _with_ro(word: str) -> str:
    """받침이 있으면 "으로", 없거나 ㄹ 받침이면 "로". "1잔으로", "1개로"."""
    last = word[-1]
    if "가" <= last <= "힣":
        final = (ord(last) - 0xAC00) % 28
        return f"{word}으로" if final not in (0, 8) else f"{word}로"
    return f"{word}로"


def lifestyle_item(clause: str) -> tuple[str, str] | None:
    text = digits(clause)
    if (m := _NEGATIVE.search(text)) or (m := _NOT_LET.search(text)):
        label = _nominal(m.group(1))
        return (label, "하지 않기") if label else None
    if m := _AVOID.search(text):
        label = _tidy_label(m.group(1))
        return (label, "피하기") if label else None
    if m := _REDUCE.search(text):
        label = _tidy_label(m.group(1))
        target = m.group(2)
        return (label, f"{_with_ro(target.strip())} 줄이기" if target else "줄이기") if label else None
    if m := _QUIT.search(text):
        label = _tidy_label(m.group(1))
        return (label, "끊기") if label else None
    if _WALK.search(text):
        return ("걷기", _amount(text) or "하기")
    if m := _EXERCISE.search(text):
        label = _tidy_label(m.group(1))
        return (label, _amount(text) or "하기") if label else None
    if m := _REST.search(text):
        amount = _amount(text)
        rest = _tidy_label(_AMOUNT.sub("", m.group(1)))
        rest = re.sub(r"^(?:은|는)\s*", "", rest)
        return (f"{rest} 쉬기".strip() if rest else "쉬기", amount or "하기")
    if m := _SLEEP.search(text):
        return ("잠", m.group(1).strip())
    return None


# ---------------------------------------------------------------- 해 올 일

_TASK = re.compile(r"^(.*?)\s*(?:계속\s*)?(재셔서|재서|적어|써|기록해|표시해|가져)")
_TASK_WORDS = [
    (re.compile(r"재셔서|재서"), "재서"),
    (re.compile(r"적어\s*오|적어\s*와"), "적어 오기"),
    (re.compile(r"써\s*오|써\s*와"), "써 오기"),
    (re.compile(r"써\s*주"), "쓰기"),
    (re.compile(r"적어\s*주"), "적기"),
    (re.compile(r"기록해"), "기록하기"),
    (re.compile(r"표시해"), "표시하기"),
    (re.compile(r"가져\s*오|가져\s*와"), "가져오기"),
]
# "집에서", "수첩에", "아침저녁으로"는 무엇을 해 오는지가 아니다.
_PLACE = re.compile(r"[가-힣]+(?:에서|으로|에)(?=\s|$)")


def homework_item(clause: str) -> tuple[str, str] | None:
    match = _TASK.search(clause)
    if not match:
        return None
    label = _tidy_label(_PLACE.sub("", match.group(1)))
    words = [word for pattern, word in _TASK_WORDS if pattern.search(clause)]
    if not label or not words:
        return None
    value = " ".join(words)
    if "계속" in clause:
        value = f"계속 {value}"
    return label, value


# ---------------------------------------------------------------- 다음 진료

_AFTER = re.compile(r"(\d+)\s*(달|개월|주|년|일)\s*(뒤|후|있다가)")

# ---------------------------------------------------------------- 진단·이상 없음·수치

# 병명 뒤 이만큼 안에 판단하는 말이 있어야 진단으로 본다. "두통 일지 써 오셨네요"의
# 두통, "감기 끝에 오는 경우가 많아요"의 감기는 진단이 아니다.
_JUDGED = re.compile(
    r"입니다|이에요|예요|이네요|보입니다|보여요|생각됩니다|생각해요|같습니다|같아요|의심|때문|있어요|있네요|있습니다|초기"
)
_JUDGE_WINDOW = 16
_NOT_JUDGED = re.compile(r"^(?:은|는|이|가)?\s*(?:아니|없|괜찮|보다)")

_NORMAL = re.compile(
    r"(?:^|\s)([가-힣]{1,8}(?:\s[가-힣]{1,8})?)(?:에서는?|은|는|도)\s*(?:이상\s*(?:소견은?\s*)?없|괜찮|문제\s*(?:는\s*)?없|정상이|정상\s*범위)"
)
_NOT_A_THING = {"그건", "이건", "지금", "오늘", "다행히", "그거", "이거", "그것", "이것", "나머지", "건", "그"}

_VALUE = re.compile(r"(?<![\d.~])\d+(?:\.\d+)?(?![\d.]|\s*~|\s*(?:분|시간|주|달|개월|년|일|번|회|알|정|살|시|월|원|층|도))")
_MARK = re.compile(
    r"목표|작년|재작년|지난번|저번|지난|예전|이번|오늘|지금|현재|\d+\s*(?:달|개월|주|년)\s*전"
)
_STANDARD_AFTER = re.compile(r"\s*(?:이|가)?\s*(?:정상|이상|미만|이하)")
_NOW = {"이번", "오늘", "지금", "현재"}
_PROCEDURE = re.compile(r"검사|내시경|촬영|엑스레이|초음파|공복$|금식|CT|MRI|자기공명|단층")
CARRY_MS = 30_000


def test_value(sentence: str, test: str = "") -> str | None:
    """"138에 86이네요. 목표가 130 아래니까" → "138/86 · 목표 130"."""
    text = digits(mask_dates(sentence))
    if test:
        name = r"\s*".join(map(re.escape, _compact(test)))
        text = re.sub(name, lambda m: " " * len(m.group()), text, flags=re.IGNORECASE)
    marks = [(m.start(), m.group()) for m in _MARK.finditer(text)]
    groups: dict[str, list[str]] = {}
    for match in _VALUE.finditer(text):
        if _STANDARD_AFTER.match(text, match.end()):
            when = "정상"
        else:
            before = [word for position, word in marks if position < match.start()]
            when = before[-1] if before else ""
            when = "" if when in _NOW else re.sub(r"\s+", " ", when)
            if when == "목표" or when.endswith("전"):
                pass
        groups.setdefault(when, []).append(match.group())
    if not groups:
        return None
    parts = []
    if "" in groups:
        parts.append("/".join(groups.pop("")))
    parts += [f"{when} {'/'.join(values)}" for when, values in groups.items()]
    return " · ".join(parts)


# ---------------------------------------------------------------- 묶기


def build_summary(
    utterances: list[Utterance],
    roles: dict[str, Role],
    *,
    drug_terms: frozenset[str] = frozenset(),
    test_terms: frozenset[str] = frozenset(),
    condition_terms: frozenset[str] = frozenset(),
    consult_date: dt.date | None = None,
    routed: Routed | None = None,
) -> list[SummaryItem]:
    if routed is None:
        routed = route(
            utterances, roles, drug_terms=drug_terms, test_terms=test_terms, consult_date=consult_date
        )
    items: list[SummaryItem] = []
    seen: set[tuple[str, str, str]] = set()

    def add(kind: str, label: str, value: str, pair: tuple[Utterance, str], date: str | None = None) -> None:
        key = (kind, _compact(label), _compact(value))
        if key in seen:
            return
        seen.add(key)
        utterance, sentence = pair
        items.append(SummaryItem(kind, label, value, utterance.start_ms, sentence.strip(), date))

    in_ = lambda bucket: {(id(u), s) for u, s in bucket}  # noqa: E731
    schedule, course, change, visit_lines = (
        in_(routed.schedule), in_(routed.course), in_(routed.change), in_(routed.visit_lines),
    )

    # --- 진단, 이상 없음
    conditions = sorted(condition_terms, key=len, reverse=True)
    for pair in routed.pairs:
        _, sentence = pair
        compact = _compact(sentence)
        taken: list[str] = []
        for term in conditions:
            key = _compact(term)
            position = compact.find(key)
            if position == -1 or any(key in other for other in taken):
                continue
            taken.append(key)
            after = compact[position + len(key) : position + len(key) + _JUDGE_WINDOW].split(",")[0]
            after = re.split(r"(?<=있)고|(?<=이)고(?=[가-힣])", after)[0]
            if _NOT_JUDGED.match(after) or not _JUDGED.search(after):
                continue
            add("diagnosis", "진단", term, pair)
        for match in _NORMAL.finditer(sentence):
            label = match.group(1).strip()
            if label in _NOT_A_THING or label.split()[-1] in _NOT_A_THING:
                continue
            add("normal", label, "이상 없음", pair)
        if re.search(r"괜찮|이상\s*없|문제\s*없", sentence):
            for term in conditions:
                key = _compact(term)
                if key in compact and compact.find(key) < len(compact):
                    after = compact[compact.find(key) + len(key) :][:25]
                    if re.search(r"괜찮|이상없|문제없", after) and not any(
                        it.kind == "normal" and key in _compact(it.label) for it in items
                    ):
                        add("normal", term, "이상 없음", pair)

    # --- 검사 수치. 이름은 바로 앞 의사 문장에서 이어받을 수 있다(묻는 말 포함).
    tests = sorted(
        (t for t in test_terms if not _PROCEDURE.search(t)), key=len, reverse=True
    )
    last_test: tuple[str, int] | None = None
    for pair in routed.every:
        utterance, sentence = pair
        compact = _compact(sentence).casefold()
        named = next((t for t in tests if _compact(t).casefold() in compact), None)
        if named is None and any(_compact(t).casefold() in compact for t in test_terms):
            last_test = None
        test = named or (
            last_test[0] if last_test and utterance.start_ms - last_test[1] <= CARRY_MS else None
        )
        if named:
            last_test = (named, utterance.start_ms)
        if test is None or is_question(sentence):
            continue
        if GIVING.search(sentence) or _MEDICINE.search(sentence):
            continue
        value = test_value(sentence, test)
        if value:
            add("test", test, value, pair)
            last_test = (test, utterance.start_ms)

    # --- 약. 초안의 약품명(사전)과, 복용·기간·바뀜 문장에 나온 이름("예방약").
    listed = {_compact(name) for name in routed.names}
    taking = schedule | course | change
    candidates: list[tuple[str, tuple[Utterance, str]]] = []
    for pair in routed.every:
        if NOT_TAKING.search(pair[1]) or (is_question(pair[1]) and (id(pair[0]), pair[1]) not in course):
            continue
        for name in drugs_in(pair[1], drug_terms):
            parts = {_compact(part) for part in name.split()}
            if parts & listed or (id(pair[0]), pair[1]) in taking:
                candidates.append((name, pair))
    for name, pair in candidates:
        longer = any(
            _compact(name) != _compact(other) and _compact(name) in _compact(other) for other, _ in candidates
        )
        if not longer:
            add("medication", "약", name, pair)

    # --- 복용법, 처방 기간, 약 바뀜, 주의. 약 이름은 앞 문장에서 이어받는다.
    carry: list[str] = []
    previous_medicine = False
    for pair in routed.every:
        utterance, sentence = pair
        key = (id(utterance), sentence)
        about_medicine = bool(_MEDICINE.search(sentence)) or bool(drugs_in(sentence, drug_terms)) or bool(
            _APPLY.search(sentence)
        )
        if not (about_medicine or key in schedule or key in course or key in change):
            previous_medicine = False
            carry = [] if not is_question(sentence) else carry
            # 약과 상관없는 주의("다리에 힘이 빠지면 응급실로")는 아래에서 따로 본다.
            continue
        context = about_medicine or previous_medicine
        previous_medicine = True
        for clause in clauses(sentence):
            named = [n for n in drugs_in(clause, drug_terms) if not NOT_TAKING.search(clause)]
            if named:
                carry = named
            if not named and _GENERIC_MEDICINE.search(clause):
                carry = []
            label = "·".join(named or carry) or "약"
            if key in schedule:
                # "하루에 두 알 넘게는 드시지 마세요"는 복용법이 아니라 상한이다.
                tokens = [] if _LIMIT.search(digits(clause)) else how_tokens(clause)
                if tokens and (named or carry or context):
                    add("how", label, " · ".join(tokens), pair)
            if key in course and not _PAST_COURSE.search(clause):
                for value in durations(clause):
                    value = digits(re.sub(r"\s*(?:분|치|씩|동안)$", "", value))
                    add("duration", label, value, pair)
            if (
                key in change
                and _CHANGE.search(clause)
                and not _CONDITIONAL.search(sentence)
                and not _REFUSED.search(clause)
            ):
                value = change_value(clause)
                if value:
                    add("change", label, value, pair)
            text = digits(clause)
            if m := _LIMIT.search(text):
                add("caution", "최대", " ".join(m.group(1).replace("하루에", "하루").split()), pair)
            elif _SELF_ADJUST.search(clause):
                add("caution", "주의", "임의로 바꾸지 않기", pair)
            elif (m := _NEGATIVE.search(text)) and context and not is_question(sentence):
                label_text = _nominal(m.group(1))
                if label_text:
                    add("caution", label_text, "하지 않기", pair)

    # --- 약 쓴 뒤의 일("오래 쓰면 안압이 오를 수 있어요")과 바로 연락할 때
    previous_medicine = False
    for pair in routed.pairs:
        _, sentence = pair
        about_medicine = bool(_MEDICINE.search(sentence) or drugs_in(sentence, drug_terms))
        for clause in clauses(sentence):
            if m := _CALL_IF.search(clause):
                label = "응급실" if "응급실" in clause else "바로 연락"
                add("caution", label, _tidy_label(m.group(1)), pair)
            elif (
                (m := _MAY_HAPPEN.search(clause))
                and (about_medicine or previous_medicine)
                and _USING.search(m.group(1))
            ):
                add("caution", "부작용", f"{_clean(m.group(1))} 수 있음", pair)
        previous_medicine = about_medicine

    # --- 생활 지도. 약 이야기가 아닌 의사 지시.
    for pair in routed.pairs:
        _, sentence = pair
        key = (id(pair[0]), sentence)
        if key in schedule or key in course or key in change or key in visit_lines:
            continue
        if _MEDICINE.search(sentence) or drugs_in(sentence, drug_terms):
            continue
        for clause in clauses(sentence):
            if _CALL_IF.search(clause):
                continue
            found = lifestyle_item(clause)
            if found:
                add("lifestyle", found[0], found[1], pair)

    # --- 해 올 일, 다음 진료
    for pair in routed.visit_lines:
        _, sentence = pair
        for clause in clauses(sentence):
            if _HOMEWORK.search(clause):
                found = homework_item(clause)
                if found:
                    add("homework", found[0], found[1], pair)
    visit = routed.visit
    if visit is not None:
        add(
            "next_visit", "다음 진료", f"{visit.day.month}월 {visit.day.day}일",
            (visit.utterance, visit.sentence), date=visit.iso,
        )
    else:
        for pair in routed.visit_lines:
            match = _AFTER.search(digits(pair[1]))
            if match:
                add("next_visit", "다음 진료", f"{match.group(1)}{match.group(2)} {match.group(3)}", pair)
                break

    merged: list[SummaryItem] = []
    for item in items:
        same = next((m for m in merged if m.kind == "test" == item.kind and m.label == item.label), None)
        if same:
            same.value = f"{same.value} · {item.value}"
            continue
        merged.append(item)
    items = merged

    order = {kind: index for index, kind in enumerate(KINDS)}
    items.sort(key=lambda item: (order[item.kind], item.at_ms))
    return items
