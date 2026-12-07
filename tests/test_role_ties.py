"""점수가 똑같을 때도 역할 판정은 매번 같아야 한다.

실제 녹음에서 한 화자의 매니저 점수와 환자 점수가 1.92 로 정확히 같았다.
배정 후보를 set 에 담아 고르던 탓에 문자열 해시가 프로세스마다 달라지는 대로
같은 전사가 한 번은 환자, 한 번은 매니저로 나왔다. 동점은 드물지 않으므로
누가 이기는지를 코드가 정해 둬야 한다.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from voice_ai.models import Role, SpeakerProfile, Utterance
from voice_ai.roles import classify, score_speaker

SRC = Path(__file__).parent.parent / "src"

DOCTOR_TEXT = "검사 결과를 보시면 수치가 높으시니까 약을 처방해 드릴게요. " * 6

# 매니저 신호("보호자분" 3.0)와 환자 신호("그냥" 1.5 + 기본값)가 정확히 같은 점수를 낸다.
TIED_TEXT = "보호자분도 그냥 같이 왔어요."

# 해시 시드를 바꿔 가며 돌릴 스크립트. 화자 목록은 표준 입력으로 받는다.
_CLASSIFY_SCRIPT = """
import json, sys
from voice_ai.models import SpeakerProfile, Utterance
from voice_ai.roles import classify

profiles = [SpeakerProfile(tag, [Utterance(tag, 0, 9_000, text)]) for tag, text in json.load(sys.stdin)]
roles, _ = classify(profiles)
print(json.dumps({r.speaker_tag: r.role.value for r in roles}))
"""


def _profile(tag: str, text: str) -> SpeakerProfile:
    return SpeakerProfile(tag, [Utterance(tag, 0, 9_000, text)])


def _roles(profiles: list[SpeakerProfile], **options) -> dict[str, Role]:
    resolved, _ = classify(profiles, **options)
    return {r.speaker_tag: r.role for r in resolved}


def _roles_under_hash_seed(seed: int, rows: list[tuple[str, str]]) -> dict[str, str]:
    done = subprocess.run(
        [sys.executable, "-c", _CLASSIFY_SCRIPT],
        input=json.dumps(rows),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(SRC)},
    )
    return json.loads(done.stdout)


def test_the_synthetic_speaker_really_is_tied():
    # 아래 테스트는 모두 이 동점에 기대고 있다. 신호 가중치가 바뀌어 동점이
    # 깨지면 조용히 아무것도 검증하지 않게 되므로 여기서 먼저 걸리게 한다.
    scores = score_speaker(_profile("speaker_01", TIED_TEXT))

    assert scores[Role.MANAGER] == scores[Role.PATIENT]
    assert scores[Role.MANAGER] > scores[Role.NURSE]


def test_a_tie_between_manager_and_patient_goes_to_the_patient():
    # 비의료인의 기본값은 환자다. 매니저는 점수로 이겨야 매니저가 된다.
    roles = _roles([_profile("speaker_00", DOCTOR_TEXT), _profile("speaker_01", TIED_TEXT)])

    assert roles == {"speaker_00": Role.DOCTOR, "speaker_01": Role.PATIENT}


def test_a_tie_does_not_depend_on_the_hash_seed():
    # Role 은 문자열 enum 이라 해시가 프로세스마다 달라진다. 한 프로세스
    # 안에서는 드러나지 않으므로 시드를 바꿔 가며 따로 띄워 본다.
    rows = [("speaker_00", DOCTOR_TEXT), ("speaker_01", TIED_TEXT)]

    seen = [_roles_under_hash_seed(seed, rows) for seed in range(1, 9)]

    assert all(roles == {"speaker_00": "DOCTOR", "speaker_01": "PATIENT"} for roles in seen), seen


def test_two_tied_speakers_do_not_depend_on_the_order_they_arrive_in():
    # 똑같이 말한 두 화자는 누가 환자고 누가 매니저인지 점수로 가를 수 없다.
    # 그래도 화자가 넘어온 순서에 따라 답이 바뀌어서는 안 된다.
    doctor = _profile("speaker_00", DOCTOR_TEXT)
    first = _profile("speaker_01", TIED_TEXT)
    second = _profile("speaker_02", TIED_TEXT)
    expected = {
        "speaker_00": Role.DOCTOR,
        "speaker_01": Role.PATIENT,
        "speaker_02": Role.MANAGER,
    }

    assert _roles([doctor, first, second]) == expected
    assert _roles([second, first, doctor]) == expected
    assert _roles([first, doctor, second]) == expected


def test_two_tied_speakers_do_not_depend_on_the_hash_seed():
    rows = [("speaker_02", TIED_TEXT), ("speaker_00", DOCTOR_TEXT), ("speaker_01", TIED_TEXT)]

    seen = [_roles_under_hash_seed(seed, rows) for seed in range(1, 9)]

    expected = {"speaker_00": "DOCTOR", "speaker_01": "PATIENT", "speaker_02": "MANAGER"}
    assert all(roles == expected for roles in seen), seen


def test_merging_breaks_the_same_tie_the_same_way():
    # 합쳐서 판정할 때만 매니저가 이기면 같은 화자가 옵션 하나로 역할이 바뀐다.
    roles = _roles(
        [_profile("speaker_00", DOCTOR_TEXT), _profile("speaker_01", TIED_TEXT)],
        merge_non_doctor=True,
    )

    assert roles == {"speaker_00": Role.DOCTOR, "speaker_01": Role.PATIENT}
