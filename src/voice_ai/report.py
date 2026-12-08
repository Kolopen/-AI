"""의사 발언에서 리포트 초안을 뽑는다.

요약을 생성하지 않고 원문 문장을 발췌한다. 의료 기록에서는 이쪽이 안전하다.
전사에 이미 "간 보호제"가 "관보제"로, "신장"이 "심장"으로 잘못 실리는 일이 있는데,
생성형에 넘기면 그런 오류가 그럴듯한 다른 말로 매끄럽게 바뀌어 알아볼 수 없게 된다.
발췌는 틀려도 원문 그대로 틀리므로 운영자가 바로 알아본다.

발췌한 문장에는 타임스탬프를 달아 원문 구간으로 되짚을 수 있게 한다.
`summary`는 채우지 않는다. 자연어 생성이 필요한 유일한 항목이고, 매니저가 쓴다.

**무엇을 담고 무엇을 버리나.** 전에는 "진료 내용"에 담을 문장을 골라 담았다(숫자가
있는 소견, "~하겠습니다" 같은 계획, 병명 뒤의 판단). 합성 진료 8건으로 재 보니 받아
적기가 완벽해도 진료 내용의 15% 만 담겼다. 의사는 "고막이 빨갛게 부어 있네요",
"연골이 좀 닳아 있어요"처럼 진료과마다 다른 말로 소견을 말해서, 고르는 그물을 아무리
넓혀도 처음 보는 진료에서는 빠진다. 생활 지도("국물 음식은 줄이시고")는 아예 담을
칸이 없었다.

그래서 거꾸로 한다. 의사의 문장을 하나씩 보고 **버릴 것**(묻는 말, 인사·맞장구,
진찰하며 하는 지시)과 **다른 칸으로 갈 것**(복용 방법, 처방 기간, 약 바뀜, 다음 방문)을
먼저 가른다. 남은 의사 문장은 모두 진료 내용이다. 빠뜨리는 것보다 하나 더 담는 쪽이
낫다. 매니저는 초안에서 지우기는 쉬워도, 빠진 말은 녹음을 다시 들어야 찾는다.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from .models import ReportDraft, Role, Utterance
from .prescription import BEFORE_SLEEP, INTERVAL, durations
from .roles import QUESTION_PATTERN, split_sentences
from .facts import is_lab_value
from .schedule import NextVisit, find_next_visit, mask_dates

# 복용 주기와 쓰는 때. 먹는 약만 있는 것이 아니라서 "주무시기 1시간 전에 뿌리시고",
# "아플 때만 드세요", "5분 간격을 두세요"처럼 쓰는 때를 말한 자리도 받는다.
_DOSE_UNIT = r"(?:한|두|세|네|반|\d+)\s*(?:알|정|캡슐|포|방울|봉|번|회)"
_SCHEDULE = re.compile(
    r"하루(에)?\s*(한|두|세|네|\d)\s*(번|알|개|정|캡슐|회)"
    r"|매일|아침|점심|저녁|식후|식전|하나씩|한\s*알씩"
    rf"|{BEFORE_SLEEP}|{INTERVAL}"
    rf"|{_DOSE_UNIT}\s*씩?\s*(?:만\s*)?(?:드세요|드시고|드십시오|넣|뿌리|바르|먹)"
    r"|(?:때|자마자)\s*(?:만\s*)?(?:드세요|드시|넣으|뿌리|바르|먹)"
    r"|간격"
    # 열이 몇 도를 넘으면 먹이는 약. 쓰는 때를 말한 것이다.
    r"|\d+(?:\.\d+)?\s*도\s*(?:넘으면|이상이면|넘을\s*때)"
)

# 약을 쓰는 동작. 약 이름이 없어도 "하루 네 번 넣으시고"는 약 이야기다.
_APPLY = re.compile(rf"{_DOSE_UNIT}|씩\s*(?:만\s*)?(?:드시|드세요|먹)|넣(?:으|어|을|고)|뿌리|바르|붙이|먹이")

# 다음 방문.
# 한자어 수도 받는다. 전사가 "4주 뒤에" 를 "사주 뒤에" 로 내놓는다. 사주나
# 이주는 다른 뜻이 있지만 뒤·후가 붙으면 기간 말고 읽을 길이 없다.
_NEXT_VISIT = re.compile(
    r"(\d+|한|두|세|석|네|여섯|일|이|삼|사|오|육|칠|팔|구|십)\s*(달|개월|주|주일|년)\s*(뒤|후|있다가)"
    r"|재검|재진|다시\s*(오|보|와)|다음에\s*(오|뵈|봐)|다음\s*진료|경과\s*(보|관찰)"
    r"|접수에서"
)

# 다음 진료까지 집에서 해 올 일. "수첩에 적어 오세요", "일지는 계속 써 주세요".
# 지시하는 꼴만 받는다. "일지 써 오셨네요"는 지난 일을 본 말이다.
_HOMEWORK = re.compile(
    r"(?:적어|써|기록해|재셔서|가져|표시해)\s*(?:오세요|와\s*주세요|주세요|주시고|오십시오)"
)

# 먹지 않는 약. "인슐린은 지금 생각하지 않으셔도 돼요"의 인슐린을 약품명에 올리면
# 처방하지 않은 약이 리포트에 남는다.
NOT_TAKING = re.compile(
    r"생각하지\s*않|않으셔도|않아도|안\s*(?:드셔|쓰셔|드시|쓰시)\s*도|필요\s*(?:는|가)?\s*없"
)

# 약이 바뀌는 말. 앞으로 바꾸겠다는 꼴만 본다. "바꾸지는 마세요"는 바뀐 것이 아니라
# 주의라서 복약 메모로 간다.
_CHANGE = re.compile(
    r"(?:올리|내리|줄이|늘리|바꾸|바꿔|추가|빼|중단|변경|교체)\s*"
    r"(?:겠|ㄹ게|할게|하겠|드릴게|드리겠|해\s*드리|합니다|했습니다|하기로)"
    r"|그대로\s*(?:드시|유지|쓰시|넣으)"
    r"|새\s*약"
)

# 앞 문장의 약을 가리키는 말. "혈압약 있잖아요. 그거를 매일 아침에 드시면 됩니다."
_REFER_BACK = re.compile(r"그거|그것|이거|이것|그\s*약|이\s*약")

# 약 이야기. "약속"·"약간"의 약은 아니다.
_MEDICINE = re.compile(r"약(?!속|간|국|하|해|점|자|사|력)|용량|밀리|mg")

# 약을 쓸 때의 주의. 복약 메모로 간다. "약하고 운동으로 먼저 해 보죠"처럼 약이 나와도
# 치료 계획인 말은 진료 내용에 남긴다. 보호자가 진료 내용을 먼저 읽는다.
_CAUTION = re.compile(
    r"마세요|마시고|마십시오|말고|드시지|먹지|조심|부작용|쓰리|졸리|졸려|임의로|넘게|이상은"
    r"|(?:하면|으면|나면|생기면)\s*(?:바로\s*)?(?:말씀|연락|오세요|오셔)"
)

# 진료 내용에 넣지 않는 말: 인사와 맞장구. 이 말들만으로 된 문장이면 버린다.
_FILLER_WORDS = re.compile(
    # 긴 말을 앞에 둔다. "어"가 먼저 걸리면 "어서 오세요"가 "서 오세요"로 남는다.
    r"어서\s*오세요|안녕히\s*가세요|안녕하세요|반갑습니다|들어오세요|앉으세요"
    r"|수고하셨습니다|감사합니다|고맙습니다|됐습니다|잠깐만요|잠시만요"
    r"|알겠어요|알겠습니다|알겠고요|그렇군요|그래요|그렇죠|그럼요|좋아요|좋습니다|맞아요|맞습니다"
    r"|네|예|아|어|음|자"
)

# 진찰하며 하는 지시와 순서 안내. 짧을 때만 본다. "식후에 20분 걸어 보세요"는 생활 지도다.
_EXAM_TALK = re.compile(
    r"(?:아|어|여|해|내|벌려|대)\s*보세요"
    r"|(?:볼게요|볼께요|볼까요|보여\s*드릴게요|설명\s*드릴게요|말씀\s*드릴게요|확인해\s*볼게요)"
)

# 수납 창구와 결제기 소리. 동행 녹음에는 진료 앞뒤로 늘 섞여 들어온다. 화자분리가
# 이것을 의사와 묶으면 "카드를 제거해 주십시오"가 진료 내용에 오른다.
_COUNTER = re.compile(
    r"결제가?\s*(?:완료|되었|됐)|카드를?\s*(?:제거|빼|넣어|꽂)|영수증|수납"
    r"|\d[\d,]*\s*원(?:입니다|이에요|이요|요)?[.!]?$"
)

# "피검사하신 거 결과 나왔어요"처럼 결과가 나왔다고만 알리는 말. 길어도 내용이 없다.
_ANNOUNCE = re.compile(r"결과\s*(?:가\s*)?나왔(?:어요|습니다|네요)[.!]?$")
_SHORT = 14


def _stamp(utterance: Utterance) -> str:
    seconds = utterance.start_ms // 1000
    return f"[{seconds // 60:02d}:{seconds % 60:02d}]"


def _doctor_sentences(
    utterances: list[Utterance], roles: dict[str, Role]
) -> list[tuple[Utterance, str]]:
    return [
        (utterance, sentence)
        for utterance in utterances
        if roles.get(utterance.speaker_tag) is Role.DOCTOR
        for sentence in split_sentences(utterance.text)
    ]


def _lines(pairs: list[tuple[Utterance, str]]) -> str:
    """문장을 시각과 함께 한 줄씩 적는다. 같은 문장은 한 번만."""
    seen: set[str] = set()
    out: list[str] = []
    for utterance, sentence in pairs:
        if sentence in seen:
            continue
        seen.add(sentence)
        out.append(f"{_stamp(utterance)} {sentence}")
    return "\n".join(out)


def is_question(sentence: str) -> bool:
    return bool(QUESTION_PATTERN.search(sentence))


def is_filler(sentence: str) -> bool:
    """인사·맞장구·진찰 중 지시처럼 리포트에 남길 내용이 없는 말인지 본다."""
    rest = _FILLER_WORDS.sub("", sentence)
    if not re.sub(r"[\s.,!~…]", "", rest):
        return True
    if _ANNOUNCE.search(sentence.strip()) or _COUNTER.search(sentence):
        return True
    compact = re.sub(r"\s+", "", sentence)
    return len(compact) <= _SHORT and bool(_EXAM_TALK.search(sentence))


def _inside_test(drug: str, spoken: str, test_terms: frozenset[str]) -> bool:
    """약 이름이 같은 진료에 나온 검사 이름에 통째로 들어 있는지 본다.

    "비타민 B12 수치가 정상"의 비타민은 처방한 약이 아니라 검사 이름이다.
    약품란에 올리면 처방하지 않은 약이 리포트에 남는다.
    """
    return any(
        test != drug and drug in test and re.sub(r"\s+", "", test).casefold() in spoken
        for test in test_terms
    )


@dataclass
class Routed:
    """의사 문장을 리포트 칸별로 가른 결과. 초안과 요약본이 같은 가름을 쓴다."""

    every: list[tuple[Utterance, str]] = field(default_factory=list)
    pairs: list[tuple[Utterance, str]] = field(default_factory=list)
    treatment: list[tuple[Utterance, str]] = field(default_factory=list)
    schedule: list[tuple[Utterance, str]] = field(default_factory=list)
    course: list[tuple[Utterance, str]] = field(default_factory=list)
    change: list[tuple[Utterance, str]] = field(default_factory=list)
    medicine: list[tuple[Utterance, str]] = field(default_factory=list)
    visit_lines: list[tuple[Utterance, str]] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    visit: NextVisit | None = None


def route(
    utterances: list[Utterance],
    roles: dict[str, Role],
    *,
    drug_terms: frozenset[str] = frozenset(),
    test_terms: frozenset[str] = frozenset(),
    consult_date: dt.date | None = None,
) -> Routed:
    """의사 발언을 문장마다 리포트 칸으로 나눈다.

    - 묻는 말은 어느 칸에도 넣지 않는다.
    - 복용 방법·처방 기간·약 바뀜·다음 방문은 해당 칸으로 간다(한 문장이 여러 칸에 갈 수 있다).
    - 약을 쓸 때의 주의는 복약 메모로 간다. 약이 나와도 치료 계획인 말은 진료 내용에 남는다.
    - 남은 의사 문장 가운데 인사·맞장구·진찰 중 지시가 아닌 것은 모두 진료 내용이다.

    약품란에는 사전에 있는 약 이름만 넣는다. 질환명과 검사명이 섞이면 리포트가 못 쓰게 된다.
    먹지 않는다고 한 약("인슐린은 생각하지 않으셔도 돼요")도 넣지 않는다.
    """
    every = _doctor_sentences(utterances, roles)
    pairs = [(u, s) for u, s in every if not is_question(s)]
    out = Routed(every=every, pairs=pairs)

    drug_names = [re.sub(r"\s+", "", term) for term in drug_terms if len(term) >= 2]

    def mentions_medicine(sentence: str) -> bool:
        compact = re.sub(r"\s+", "", sentence)
        return bool(_MEDICINE.search(sentence)) or any(name in compact for name in drug_names)

    # 처방 기간은 묻는 꼴이어도 담는다. "약은 한 5일 드려볼까요?"는 처방을 정하는 말이다.
    out.course = [pair for pair in every if durations(pair[1])]
    in_course = {(id(u), s) for u, s in out.course}

    previous_about_medicine = False
    for pair in pairs:
        utterance, sentence = pair
        masked = mask_dates(sentence)
        # "간 보호제 있잖아요. 그거를 매일 하루에 하나씩"처럼 약 이름은 앞 문장에 있다.
        about_medicine = mentions_medicine(sentence)
        # 앞 문장의 약을 이어받는 것은 이 문장에 약을 쓰는 말("하나씩만 드시면")이 있을 때만이다.
        # "약은 석 달 치 드리고" 다음의 "식후에 20~30분 걸으시면"은 생활 지도다.
        context_medicine = about_medicine or (
            previous_about_medicine and bool(_APPLY.search(sentence) or _REFER_BACK.search(sentence))
        )
        previous_about_medicine = about_medicine

        placed = (id(utterance), sentence) in in_course
        if _NEXT_VISIT.search(sentence) or _HOMEWORK.search(sentence):
            out.visit_lines.append(pair)
            placed = True
        # 때를 말해도 약 이야기가 아니면 복용 방법이 아니다. "식후에 20분 걸으시면",
        # "자기 3시간 전부터는 드시지 마세요"는 생활 지도라 진료 내용으로 간다.
        if _SCHEDULE.search(masked) and (context_medicine or _APPLY.search(sentence)):
            out.schedule.append(pair)
            placed = True
        if about_medicine and _CHANGE.search(sentence):
            out.change.append(pair)
            placed = True
        if placed:
            continue
        if about_medicine and _CAUTION.search(sentence):
            out.medicine.append(pair)
        elif not is_filler(sentence):
            out.treatment.append(pair)

    # 전사는 "간 보호제", 사전은 "간보호제"처럼 띄어쓰기가 어긋나므로 공백을 지우고 맞춘다.
    spoken = re.sub(
        r"\s+", "", " ".join(sentence for _, sentence in pairs if not NOT_TAKING.search(sentence))
    ).casefold()
    names = sorted(
        term
        for term in drug_terms
        if re.sub(r"\s+", "", term).casefold() in spoken
        and not _inside_test(term, spoken, test_terms)
        # 전사가 검사 이름을 깨뜨리면 위 그물을 빠져나간다. "비타민 B12
        # 수치" 가 "비타민이 기십 이 점수치" 로 흘러 비타민이 복용 약으로
        # 올라갔다. 먹지 않는 약이 진료 기록에 남는 자리다.
        and not is_lab_value(re.sub(r"\s+", "", term).casefold(), spoken)
    )
    # "소염진통제"를 말했는데 "진통제"가 따로 오르면 먹지 않는 약이 하나 더 생긴다.
    out.names = [
        name
        for name in names
        if not any(other != name and re.sub(r"\s+", "", name) in re.sub(r"\s+", "", other) for other in names)
    ]

    out.visit = (
        find_next_visit(pairs, consult_date=consult_date) if consult_date is not None else None
    )
    visit = out.visit
    if visit is not None and all(sentence != visit.sentence for _, sentence in out.visit_lines):
        # 날짜를 뽑아낸 문장은 메모에도 반드시 남긴다. 매니저가 근거를 봐야 한다.
        out.visit_lines.append((visit.utterance, visit.sentence))
        out.treatment = [pair for pair in out.treatment if pair[1] != visit.sentence]
    out.visit_lines.sort(key=lambda pair: pair[0].start_ms)
    return out


def build_report_draft(
    utterances: list[Utterance],
    roles: dict[str, Role],
    *,
    drug_terms: frozenset[str] = frozenset(),
    test_terms: frozenset[str] = frozenset(),
    condition_terms: frozenset[str] = frozenset(),
    consult_date: dt.date | None = None,
) -> ReportDraft:
    """의사 발언을 리포트 칸에 담는다. 가르는 규칙은 `route` 에 있다.

    `consult_date`를 주면 "10월 20일날 오세요" 같은 문장에서 후속 예약 날짜를
    값으로 뽑아 `next_visit_at`에 넣는다. 말한 날짜에는 연도가 없으므로
    진료일이 있어야 연도를 정할 수 있다.

    `condition_terms`는 지금은 쓰지 않는다. 진료 내용을 병명으로 고르던 때의 인자다.
    """
    routed = route(
        utterances, roles, drug_terms=drug_terms, test_terms=test_terms, consult_date=consult_date
    )
    visit = routed.visit
    return ReportDraft(
        treatment_notes=_lines(routed.treatment),
        medication_name=", ".join(routed.names),
        medication_schedule_note=_lines(routed.schedule),
        # 복약 메모: 처방 기간이 먼저, 그 밖의 약 이야기(주의, 쓰는 법)가 뒤에.
        medication_notes=_lines(routed.course + routed.medicine),
        medication_change_summary=_lines(routed.change),
        next_visit_note=_lines(routed.visit_lines),
        next_visit_at=visit.iso if visit is not None else None,
        # 자연어 생성이 필요한 유일한 항목. 매니저가 확인하며 쓴다.
        summary="",
    )
