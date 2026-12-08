"""리포트 평가 묶음(tests/fixtures/report_eval)의 점수가 떨어지지 않는지 본다.

점수 자체를 올리려고 이 테스트의 기준을 바꾸지 않는다. 규칙을 고쳐서 점수가 오르면
기준을 올린다. holdout 은 규칙을 고칠 때 보지 않는 묶음이다.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("eval_report", ROOT / "scripts" / "eval_report.py")
eval_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_report)

# 2026-12-08 에 잰 값에서 조금 아래로 둔다. 규칙을 바꿔 이 밑으로 내려가면 무엇이 빠졌는지 본다.
FLOOR = {"dev": 0.9, "holdout": 0.85}


@pytest.mark.parametrize("name", sorted(FLOOR))
def test_담아야_할_말을_담는다(name):
    rows = [eval_report.score(case, show=False) for case in sorted((eval_report.CASES / name).glob("*.txt"))]
    got = sum(field[0] for row in rows for field in row["fields"].values())
    want = sum(field[1] for row in rows for field in row["fields"].values())

    assert got / want >= FLOOR[name], f"{name}: {got}/{want}"
    assert sum(len(row["forbidden"]) for row in rows) <= 1
    assert all(row["next_visit_at"][0] for row in rows)


# 요약본. 2026-12-08 에 잰 값: dev 44/44, holdout 은 처음 볼 때 44/49 였고 holdout 을 보고 고친 뒤 48/49.
SUMMARY_FLOOR = {"dev": 0.9, "holdout": 0.85}


@pytest.mark.parametrize("name", sorted(SUMMARY_FLOOR))
def test_요약본이_담아야_할_낱말을_담는다(name):
    rows = [eval_report.score(case, show=False) for case in sorted((eval_report.CASES / name).glob("*.txt"))]
    got = sum(row["summary"]["got"] for row in rows)
    want = sum(row["summary"]["want"] for row in rows)

    assert got / want >= SUMMARY_FLOOR[name], f"{name}: {got}/{want}"
    assert not [f for row in rows for f in row["summary"]["forbidden"]]
