"""화자 역할 판정.

발화 하나하나를 분류하면 "네", "음..." 같은 짧은 응답에서 계속 흔들리므로,
화자별로 발화를 전부 모아 한 번에 판정한다. 규칙 기반 베이스라인이며
온프레미스 LLM이 붙으면 이 점수를 사전 확률로 넘겨준다.
"""

from __future__ import annotations

import re
from itertools import permutations

from .models import Method, Role, SpeakerProfile, SpeakerRole

Signal = tuple[re.Pattern[str], float]

# 의사: 처방·진단 어휘와 지시형 종결이 결정적
DOCTOR_SIGNALS: list[Signal] = [
    (re.compile(r"처방|복용|투약|항생제|주사|시술|수술|염증|소견|진단"), 3.0),
    (re.compile(r"검사|수치|초음파|엑스레이|CT|MRI|재검|경과|추적"), 2.5),
    (re.compile(r"(드시|드셔|하시|해보시|드셔보|쉬시|주시)(면|고|는|세요|십시오)"), 2.0),
    (re.compile(r"하시면 됩니다|하셔야|중단하시|끊으시|유지하시"), 2.5),
    # 약을 주겠다는 말. 수치도 검사도 없는 짧은 진료에서는 이것이 의사를 가르는
    # 거의 유일한 단서다("약은 한 5일 드려볼까요", "5일 약 같이 드릴게요").
    # 매니저의 "전달드릴게요", 직원의 "안내해 드릴게요"는 약을 주는 말이 아니다.
    (
        re.compile(
            r"(?:약|스프레이|연고|안약|일\s*치|일\s*분|주\s*치|달\s*분|달\s*치|\d+\s*일)"
            r"(?:(?!전달|안내|말씀|설명)[^.?!]){0,12}"
            r"(?:드릴게|드릴께|드리겠|드려\s*볼|드렸)"
        ),
        3.0,
    ),
    (re.compile(r"보시면|결과가|결과를 보니|지금 보니|말씀드리면"), 1.5),
    (re.compile(r"언제부터|어디가|어떻게 아프|불편하신|아프신|드시고 계신"), 2.0),
    # 주체 높임. 의사는 환자의 행위를 높이고, 환자는 자기 행위를 높이지 않는다.
    # 이 방향성이 두 사람을 가르는 가장 넓은 신호다.
    (re.compile(r"시면|시고|시니|시는|신데|시죠|시잖|셔야|셔서|셨|세요|십시오|으시"), 2.0),
]

# 대리 질문 화법. 남이 물은 것을 옮겨 말하는 꼴이고, 의사는 환자에 대해
# 이렇게 말하지 않는다. 매니저를 쓰는 이유가 바로 이 자리다.
#
# 점수로 겨루게 두면 진다. 매니저가 보호자 질문을 옮기면서 의학 용어를 같이
# 말하기 때문이다("편두통과 관련된 건지 여쭤봐 달라고 하셨어요"). 실제
# 녹음에서 의사 5.0 대 매니저 3.5 로 뒤집혀 대리 질문이 통째로 사라졌다.
PROXY_QUESTION = re.compile(
    r"여쭤|여쭙|여쭈|물어보셨|물어봐\s*달라|물어보라"
    # "궁금해하셨어요"가 whisper 에서 "궁금하셨어요"로 나왔다. 해를 안 넣어도 받는다.
    r"|궁금\s*(?:해\s*)?하셨|궁금하다고|알고\s*싶어\s*하셔|질문\s*(?:을\s*)?주셨|확인\s*부탁"
)

# 인사말에서는 환자도 상대를 높인다("추석 잘 보내시고요"). 주체 높임이 뒤집히는
# 유일한 자리이고, 리포트에 담을 내용도 없으므로 아예 분류에서 뺀다.
GREETING = re.compile(r"감사합니다|고맙습니다|안녕히|수고하세|잘 보내|다음에 또|들어가세요")

# 매니저: 대리 질문 프레임과 3인칭 환자 지칭
MANAGER_SIGNALS: list[Signal] = [
    (re.compile(r"여쭤|여쭙|여쭈"), 3.5),
    (re.compile(r"보호자(분|님)|가족(분|님)|따님|아드님|자제분"), 3.0),
    (re.compile(r"대신 (여쭤|물어|말씀)|전달(드리|받)|확인 부탁"), 3.0),
    (re.compile(r"어머님|아버님|환자분|할머님|할아버님"), 2.0),
    (re.compile(r"메모|적어|기록|정리해서"), 2.0),
    # "혹시"는 뺀다. 누구나 쓰는 말인데 이것만으로 매니저가 되어, 의사의
    # "혹시 있었나요?"가 매니저 질문으로 잡히고 엉뚱한 답변이 붙었다.
    (re.compile(r"괜찮으실까요|가능할까요|될까요"), 1.0),
    (re.compile(r"다음 진료|예약|언제 (다시|오면)|접수"), 1.0),
]

# 환자: 1인칭 서술과 수용 반응.
# 재진 상담에서는 환자가 증상을 호소하기보다 설명을 듣고 짧게 반응하는 쪽에 가깝다.
PATIENT_SIGNALS: list[Signal] = [
    (re.compile(r"제가|저는|저도|저한테"), 2.0),
    (re.compile(r"아파요|아픕니다|아프고|불편해요|어지러|쑤시|저려|답답"), 3.0),
    # "같기는 해요"는 의사의 추측 표현이라 자기 행위 서술에서 제외한다.
    (re.compile(r"(?<!같)기는 (해요|합니다|하는데|한데)"), 2.0),
    (re.compile(r"알겠습니다|그렇군요|해야겠네요|그래야겠"), 2.0),
    (re.compile(r"잘 모르겠|그냥|글쎄|좀 그래요"), 1.5),
]

# 비의료인 화자의 기본값. 매니저 화법이 없으면 환자로 수렴시킨다.
PATIENT_PRIOR = 0.5

# 이보다 내용이 적고 어휘 신호가 없으면 텍스트만으로는 판정하지 않는다.
LOW_SIGNAL_CHARS = 60

# 밀도를 잴 때 쓰는 바닥 길이. 이보다 적게 말한 화자는 이만큼 말한 것으로 쳐서
# 몇 마디에 어휘가 몰린 것만으로 1위가 되지 않게 한다.
SHORT_SPEAKER_CHARS = 300

# 이 아래 신뢰도는 운영자 검수 큐로 올린다. 검수 결과가 학습 데이터가 된다.
REVIEW_THRESHOLD = 0.6

# 이 점수에 못 미치면 의사가 녹음에 없거나 전사가 망가진 것으로 본다.
# 100자당 점수다. 실제 녹음에서 의사는 4.6~9.3, 비의사 최고가 3.8 이었다.
DOCTOR_MIN_SCORE = 3.0

NURSE_SIGNALS: list[Signal] = [
    (re.compile(r"체온|혈압|재겠습니다|수납|접수|대기|성함|들어오세요"), 3.0),
]

SIGNALS: dict[Role, list[Signal]] = {
    Role.DOCTOR: DOCTOR_SIGNALS,
    Role.MANAGER: MANAGER_SIGNALS,
    Role.PATIENT: PATIENT_SIGNALS,
    Role.NURSE: NURSE_SIGNALS,
}

# 한 명씩만 존재한다고 보는 역할. 나머지는 UNKNOWN으로 남긴다.
EXCLUSIVE_ROLES = (Role.DOCTOR, Role.MANAGER, Role.PATIENT, Role.NURSE)

# 의문 어미는 문장 끝에 온다. 어디서든 찾으면 "제가요 그 개선동으로 하고요"의
# "가요"가 질문이 되고, 엉뚱한 의사 발언이 답변으로 붙는다. 한국어 파인튜닝
# 모델은 물음표를 아예 안 찍어서 이 규칙으로만 가려야 한다.
#
# "나요"는 "-나요?" 의문형이기도 하고 "나다"의 서술형이기도 하다("기억이 잘
# 안 나요"). 앞에 안·못이 오면 서술형으로 본다. 의문형은 어간에 붙으므로
# "안 되나요?" 같은 진짜 질문은 "되" 다음이라 걸리지 않는다.
_QUESTION_ENDING = r"까요|(?<!안 )(?<!못 )나요|가요|습니까|ㅂ니까|인가요|은지요|ㄹ까요"
QUESTION_PATTERN = re.compile(rf"\?|(?:{_QUESTION_ENDING})\s*[.!]?\s*$")

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

# 한국어 종결·연결 어미. 전사에 마침표가 없을 때 절을 가르는 기준이 된다.
_CLAUSE_ENDING = re.compile(
    r"(습니다|ㅂ니다|거든요|잖아요|는데요|겠네요|같아요|있어요|"
    r"니까|는데|세요|어요|아요|해요|고요|죠)\s+"
)

# 이보다 긴 조각만 절로 다시 가른다. 문장 부호가 제대로 붙은 전사는 건드리지 않는다.
_LONG_ENOUGH_TO_SPLIT = 60


def split_sentences(text: str) -> list[str]:
    """문장으로 가른다.

    SenseVoice 한국어 출력에는 마침표가 거의 붙지 않아 구간 하나가 통째로 한 문장이
    된다. 그대로 두면 리포트 항목마다 문단 전체가 들어가 쓸 수 없다. 마침표로 가른
    뒤에도 여전히 긴 조각은 종결·연결 어미로 한 번 더 가른다.
    """
    pieces: list[str] = []
    for piece in _SENTENCE_BOUNDARY.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= _LONG_ENOUGH_TO_SPLIT:
            pieces.append(piece)
            continue
        pieces.extend(_split_clauses(piece))
    return pieces


def _split_clauses(text: str) -> list[str]:
    """어미 뒤에서 자른다. 어미는 앞 절에 남기고 그 뒤 공백은 버린다."""
    clauses: list[str] = []
    cursor = 0
    for match in _CLAUSE_ENDING.finditer(text):
        clause = text[cursor : match.end(1)].strip()
        if clause:
            clauses.append(clause)
        cursor = match.end()

    tail = text[cursor:].strip()
    if tail:
        clauses.append(tail)
    return clauses


def _without_greetings(text: str) -> str:
    return " ".join(s for s in split_sentences(text) if not GREETING.search(s))


def question_ratio(profile: SpeakerProfile) -> float:
    if not profile.utterance_count:
        return 0.0
    hits = sum(1 for u in profile.utterances if QUESTION_PATTERN.search(u.text))
    return hits / profile.utterance_count


def lexical_score(profile: SpeakerProfile, role: Role) -> float:
    """역할 신호의 밀도. 100자당 점수로 센다.

    발화 개수로 나누면 화자분리가 잘게 쪼갤수록 점수가 떨어진다. 같은 의사가
    실제 녹음에서 클로바로는 3.33, 우리 화자분리로는 1.45 를 받았다. 쪼개는
    방식은 누가 말했는지와 아무 상관이 없으므로 점수가 흔들려서는 안 된다.

    짧은 화자는 바닥을 둔다. 매니저가 "기형 검사", "치매", "확진" 처럼 의사
    어휘를 옮겨 말하면 177자 안에서 밀도가 의사만큼 올라간다.
    """
    text = _without_greetings(profile.text)
    raw = sum(weight * len(pattern.findall(text)) for pattern, weight in SIGNALS[role])
    return raw / (max(len(profile.text), SHORT_SPEAKER_CHARS) / 100)


def has_lexical_evidence(profile: SpeakerProfile) -> bool:
    return any(lexical_score(profile, role) > 0 for role in EXCLUSIVE_ROLES)


def score_speaker(profile: SpeakerProfile) -> dict[Role, float]:
    """화자 하나에 대해 역할별 점수를 낸다.

    구조 특징(발화 길이, 질문 비율)은 어휘 근거를 보강만 하고 역할을 새로 만들지는 않는다.
    질문을 많이 한다고 매니저인 것이 아니라 대리 질문 화법이 있어야 매니저다.
    """
    scores = {role: lexical_score(profile, role) for role in EXCLUSIVE_ROLES}
    scores[Role.PATIENT] += PATIENT_PRIOR

    # 대리 질문 화법이 이미 잡힌 화자에 한해 질문 비율로 힘을 실어준다.
    if scores[Role.MANAGER] > 0:
        scores[Role.MANAGER] += question_ratio(profile) * 2.0

    return scores


# 의학 용어 하나가 문장 단위 판정에 주는 가중치.
MEDICAL_TERM_WEIGHT = 1.5


def sentence_role(
    sentence: str, *, medical_terms: frozenset[str] = frozenset()
) -> tuple[Role, float]:
    """문장 하나의 역할을 점수로 가른다. 화자분리 없이 전사문만 있을 때 쓴다.

    의사와 비의사는 화법이 극단적으로 달라서 문장만 보고도 대부분 갈린다.
    다만 "네", "맞습니다" 같은 짧은 맞장구는 텍스트에 단서가 없어 가를 수 없다.
    그런 문장은 UNKNOWN으로 두는데, 리포트에 담을 내용이 없으므로 손해가 아니다.

    인사말은 주체 높임이 뒤집히는 자리라 아예 판정하지 않는다.
    대리 질문 화법은 점수를 겨루지 않고 바로 매니저로 본다.
    """
    if GREETING.search(sentence):
        return Role.UNKNOWN, 0.0
    if PROXY_QUESTION.search(sentence):
        return Role.MANAGER, 0.9

    doctor = sum(w * len(p.findall(sentence)) for p, w in SIGNALS[Role.DOCTOR])
    doctor += MEDICAL_TERM_WEIGHT * sum(1 for term in medical_terms if term in sentence)

    other_role, other_score = Role.UNKNOWN, 0.0
    for role in (Role.PATIENT, Role.MANAGER, Role.NURSE):
        score = sum(w * len(p.findall(sentence)) for p, w in SIGNALS[role])
        if score > other_score:
            other_role, other_score = role, score

    if doctor == 0 and other_score == 0:
        return Role.UNKNOWN, 0.0
    if doctor > other_score:
        return Role.DOCTOR, _margin_to_confidence(doctor - other_score)
    return other_role, _margin_to_confidence(other_score - doctor)


def doctor_score(profile: SpeakerProfile) -> float:
    return lexical_score(profile, Role.DOCTOR)


def identify_doctor(profiles: list[SpeakerProfile]) -> tuple[str | None, float]:
    """의사를 먼저, 독립적으로 찾는다.

    가장 중요한 판정이므로 다른 화자의 모호함이 여기에 영향을 주면 안 된다.
    배정 최적화에 섞으면 환자·매니저 쪽 점수가 흔들릴 때 의사 판정까지 같이 흔들린다.
    """
    if not profiles:
        return None, 0.0

    ranked = sorted((doctor_score(p), p.speaker_tag) for p in profiles)
    top_score, top_tag = ranked[-1]
    if top_score < DOCTOR_MIN_SCORE:
        return None, 0.0

    runner_up = ranked[-2][0] if len(ranked) > 1 else 0.0
    return top_tag, _margin_to_confidence(top_score - runner_up)


# 점수가 똑같을 때 앞에 있는 역할이 이긴다. 비의료인의 기본값은 환자이고
# (PATIENT_PRIOR), 매니저와 간호사는 점수로 이겨야 그 역할이 된다.
# sentence_role 이 동점에서 고르는 순서와 같다.
#
# 순서를 정해 두지 않으면 실행할 때마다 답이 달라진다. 실제 녹음에서 한 화자의
# 매니저 점수와 환자 점수가 1.92 로 같았는데, 배정 후보를 set 에 담아 고르다
# 보니 같은 전사가 해시 시드에 따라 환자와 매니저를 오갔다.
TIE_BREAK_ORDER = (Role.PATIENT, Role.MANAGER, Role.NURSE, Role.UNKNOWN)


def _non_doctor_roles(manager_locked: bool) -> list[Role]:
    """의사가 아닌 화자가 받을 수 있는 역할. 동점일 때 이기는 순서대로 돌려준다."""
    return [
        role
        for role in TIE_BREAK_ORDER
        if role is not Role.UNKNOWN and not (manager_locked and role is Role.MANAGER)
    ]


def _tie_break(assignment: tuple[Role, ...]) -> tuple[int, ...]:
    """점수가 같은 배정끼리 견줄 때 쓰는 값. 클수록 먼저 고른다.

    앞선 화자부터 TIE_BREAK_ORDER 에서 앞에 있는 역할을 받은 배정이 이긴다.
    """
    return tuple(-TIE_BREAK_ORDER.index(role) for role in assignment)


def _assignment_score(
    profiles: list[SpeakerProfile],
    matrix: dict[str, dict[Role, float]],
    assignment: tuple[Role, ...],
) -> float:
    return sum(matrix[p.speaker_tag][role] for p, role in zip(profiles, assignment))


def classify(
    profiles: list[SpeakerProfile],
    *,
    manager_speaker_tag: str | None = None,
    merge_non_doctor: bool = False,
) -> tuple[list[SpeakerRole], list[str]]:
    """화자 목록에 역할을 배정하고 (배정 결과, 경고) 를 돌려준다.

    의사를 먼저 확정하고 나머지를 배정한다. 의사와 비의사를 가르는 것이
    환자와 매니저를 가르는 것보다 중요하므로 두 판정을 분리한다.

    manager_speaker_tag가 주어지면(성문 매칭 성공) 그 화자는 매니저로 고정한다.

    merge_non_doctor는 화자분리가 한 사람을 여러 명으로 쪼갠 것이 확인됐을 때 쓴다.
    비의사 화자를 한 사람으로 합쳐 판정하고, 합쳐진 태그를 merged_from에 남긴다.
    텍스트만으로 동일인 여부를 알 수는 없으므로 호출자가 판단해 넘겨야 한다.
    """
    if not profiles:
        return [], []

    matrix = {p.speaker_tag: score_speaker(p) for p in profiles}
    resolved: list[SpeakerRole] = []
    warnings: list[str] = []

    doctor_tag, doctor_confidence = identify_doctor(profiles)
    if doctor_tag is None:
        warnings.append(
            "의사를 특정하지 못했습니다. 진료 어휘가 잡히지 않아 녹음 구간이나 "
            "전사 품질을 먼저 확인해야 합니다."
        )
    else:
        resolved.append(
            SpeakerRole(
                speaker_tag=doctor_tag,
                role=Role.DOCTOR,
                confidence=doctor_confidence,
                method=Method.TEXT_PATTERN,
                scores={r.value: round(s, 3) for r, s in matrix[doctor_tag].items()},
                needs_review=doctor_confidence < REVIEW_THRESHOLD,
            )
        )

    rest = [p for p in profiles if p.speaker_tag != doctor_tag]
    if not rest:
        return sorted(resolved, key=lambda s: s.speaker_tag), warnings

    if merge_non_doctor:
        resolved.extend(_classify_merged(rest, manager_speaker_tag))
        return sorted(resolved, key=lambda s: s.speaker_tag), warnings

    locked = [p for p in rest if p.speaker_tag == manager_speaker_tag]
    open_profiles: list[SpeakerProfile] = []

    for profile in rest:
        scores = {r.value: round(s, 3) for r, s in matrix[profile.speaker_tag].items()}
        if profile.speaker_tag == manager_speaker_tag:
            resolved.append(
                SpeakerRole(profile.speaker_tag, Role.MANAGER, 1.0, Method.VOICEPRINT, scores)
            )
        elif not has_lexical_evidence(profile) and profile.char_count < LOW_SIGNAL_CHARS:
            resolved.append(
                SpeakerRole(
                    profile.speaker_tag, Role.UNKNOWN, 0.2, Method.TEXT_PATTERN, scores, needs_review=True
                )
            )
            warnings.append(
                f"{profile.speaker_tag}: 발화가 {profile.char_count}자뿐이고 역할 신호가 없어 "
                "텍스트만으로 판정할 수 없습니다. 다른 비의사 화자와 같은 사람이 "
                "쪼개져 나온 것일 수 있으니 확인이 필요합니다."
            )
        else:
            open_profiles.append(profile)

    if open_profiles:
        # 동점일 때 누가 "앞선 화자"인지는 태그로 정한다. 화자가 넘어온 순서에
        # 기대면 같은 대화가 호출자에 따라 다르게 판정된다.
        open_profiles.sort(key=lambda p: p.speaker_tag)
        candidates = _non_doctor_roles(bool(locked))
        padded = candidates + [Role.UNKNOWN] * max(0, len(open_profiles) - len(candidates))
        # 후보를 set 에 담지 않는다. Role 은 문자열 enum 이라 순회 순서가 프로세스마다
        # 달라진다. 중복은 순서를 지키며 걷어내고, 동점은 _tie_break 가 가른다.
        best = max(
            dict.fromkeys(permutations(padded, len(open_profiles))),
            key=lambda a: (_assignment_score(open_profiles, matrix, a), _tie_break(a)),
        )

        for profile, role in zip(open_profiles, best):
            scores = matrix[profile.speaker_tag]
            confidence = _speaker_confidence(scores, role)
            resolved.append(
                SpeakerRole(
                    speaker_tag=profile.speaker_tag,
                    role=role,
                    confidence=confidence,
                    method=Method.TEXT_PATTERN,
                    scores={r.value: round(s, 3) for r, s in scores.items()},
                    needs_review=confidence < REVIEW_THRESHOLD,
                )
            )

    return sorted(resolved, key=lambda s: s.speaker_tag), warnings


def _classify_merged(
    rest: list[SpeakerProfile], manager_speaker_tag: str | None
) -> list[SpeakerRole]:
    """비의사 화자를 한 사람으로 합쳐 판정하고, 원래 태그마다 같은 결과를 돌려준다.

    태그별로 결과를 내야 하위 단계(Q&A 페어링)가 그대로 동작한다.
    """
    if manager_speaker_tag and any(p.speaker_tag == manager_speaker_tag for p in rest):
        return [
            SpeakerRole(p.speaker_tag, Role.MANAGER, 1.0, Method.VOICEPRINT, {})
            for p in rest
        ]

    merged = SpeakerProfile(
        speaker_tag="merged_non_doctor",
        utterances=[u for p in rest for u in p.utterances],
    )
    scores = score_speaker(merged)
    role = max(_non_doctor_roles(False), key=lambda r: scores[r])
    confidence = _speaker_confidence(scores, role)
    tags = sorted(p.speaker_tag for p in rest)

    return [
        SpeakerRole(
            speaker_tag=tag,
            role=role,
            confidence=confidence,
            method=Method.ELIMINATION,
            scores={r.value: round(s, 3) for r, s in scores.items()},
            needs_review=confidence < REVIEW_THRESHOLD,
            merged_from=[t for t in tags if t != tag],
        )
        for tag in tags
    ]


def _speaker_confidence(scores: dict[Role, float], assigned: Role) -> float:
    """배정된 역할과 그 화자의 차순위 역할 사이의 점수 차로 낸다.

    전역 배정 점수 차를 쓰면 판정 불가 화자 하나가 다른 화자의 확신까지 끌어내린다.
    """
    if assigned is Role.UNKNOWN:
        return 0.2
    others = [s for r, s in scores.items() if r is not assigned]
    return _margin_to_confidence(scores.get(assigned, 0.0) - (max(others) if others else 0.0))


def _margin_to_confidence(margin: float) -> float:
    """1위와 2위의 점수 차를 0~1 신뢰도로 눌러 담는다."""
    return round(min(0.99, max(0.30, margin / (margin + 2.0))) if margin > 0 else 0.30, 2)
