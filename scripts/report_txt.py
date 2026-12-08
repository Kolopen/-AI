"""녹음을 분석해 사람이 읽을 txt 로 적는다. 요약본, 리포트 초안, 전체 대화를 한 파일에.

    # 녹음부터 (VOICE_MODEL, VOICE_SEGMENTATION, VOICE_EMBEDDING 이 있어야 한다)
    python scripts/report_txt.py 녹음.m4a --department 내과 --speakers 3 --out data/real/report_check

    # 이미 받은 결과(JSON)를 txt 로만
    python scripts/report_txt.py 결과.json --out data/real/report_check

결과에는 실제 진료 내용이 들어간다. `--out` 은 깃에서 빠지는 `data/real/` 아래로 두고,
파일을 밖으로 보내지 않는다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

ROLE = {"DOCTOR": "의사", "PATIENT": "환자", "MANAGER": "매니저", "NURSE": "간호사", "UNKNOWN": "모름"}

KIND = {
    "diagnosis": "진단",
    "normal": "이상 없음",
    "test": "검사 수치",
    "medication": "약",
    "change": "약 바뀜",
    "how": "복용법",
    "duration": "처방 기간",
    "caution": "주의",
    "lifestyle": "생활 지도",
    "homework": "해 올 일",
    "next_visit": "다음 진료",
}

# 보호자 앱에 보이는 이름 순서.
FIELDS = [
    ("summary", "진료 요약", "비워 둠. 매니저가 쓴다"),
    ("treatment_notes", "진료 메모", ""),
    ("medication_name", "약품명", ""),
    ("medication_change_summary", "변경 내용", ""),
    ("medication_schedule_note", "복용 시점", ""),
    ("medication_notes", "복약 메모", ""),
    ("next_visit_note", "다음 진료 메모", ""),
    ("next_visit_at", "다음 진료 날짜", ""),
]


def clock(ms: int) -> str:
    seconds = int(ms) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


# 맞대기(두 번째 모델) 경고. "[01:15] 숫자가 엇갈립니다. '216'은(는) 이쪽에만 ..." 처럼 온다.
_STAMP = re.compile(r"^\[(\d+):(\d+)\]")
_QUOTED = re.compile(r"'([^']+)'")
# 숫자 경고는 15초 칸으로 묶어 견준다(crosscheck.NUMBER_BUCKET_MS). 그 안팎이면 같은 자리로 본다.
_NEAR_MS = 15_000


def disagreements(result: dict) -> list[tuple[int, str, list[str]]]:
    """두 엔진이 엇갈린 자리: (시각 ms, 경고 원문, 엇갈린 말들)."""
    found = []
    for line in result.get("operations", {}).get("details", []):
        stamp = _STAMP.match(line)
        if not stamp or not ("엇갈립니다" in line or "다른 엔진" in line):
            continue
        at = (int(stamp.group(1)) * 60 + int(stamp.group(2))) * 1000
        words = [w.strip() for quoted in _QUOTED.findall(line) for w in re.split(r"[,\s]+", quoted) if w.strip()]
        found.append((at, line, words))
    return found


def _flags(item: dict, crossed: list[tuple[int, str, list[str]]]) -> list[str]:
    """요약본 항목의 낱말을 다른 엔진이 다르게 들었으면 그 경고를 돌려준다."""
    text = re.sub(r"\s+", "", f"{item['label']}{item['value']}{item['quote']}")
    hits = []
    for at, line, words in crossed:
        if abs(at - item["at_ms"]) > _NEAR_MS:
            continue
        if any(re.sub(r"\s+", "", w) in text for w in words):
            hits.append(line)
    return hits


def render(result: dict, *, source: str) -> str:
    meta = result.get("meta", {})
    out: list[str] = []
    out.append("보들 음성 분석 결과 확인")
    out.append("※ 실제 진료 내용입니다. 메신저·클라우드로 보내지 마세요.")
    out.append("")
    out.append(f"녹음        {source}")
    if meta:
        out.append(f"진료과      {meta.get('department') or '-'}")
        if meta.get("audio_seconds") is not None:
            out.append(
                f"녹음 길이   {clock(meta['audio_seconds'] * 1000)}   처리 {meta.get('processing_seconds')}초"
                f"   엔진 {meta.get('engine')}"
                + (f" (맞대기 {meta.get('compare_engine')})" if meta.get("compared") else "")
            )
    speakers = ", ".join(
        f"{s['speaker_tag']}={ROLE.get(s['role'], s['role'])}({s['confidence']:.2f})"
        for s in result.get("speakers", [])
    )
    out.append(f"화자        {speakers or '-'}")
    counts = result.get("operations", {}).get("counts", {})
    out.append(f"운영 경고   {', '.join(f'{k} {v}' for k, v in counts.items()) or '없음'}")
    crossed = disagreements(result)
    if meta.get("compared"):
        out.append(f"맞대기      두 모델이 엇갈린 자리 {len(crossed)}곳. 요약본에 걸린 것은 ⚠ 로 표시")
    else:
        out.append("맞대기      안 함 (두 번째 모델을 켜지 않고 돌렸다)")

    out.append("")
    out.append("━━━━━━━━ 1. 요약본 (앞말 - 뒷말) ━━━━━━━━")
    items = result.get("report_summary", [])
    if not items:
        out.append("  (없음)")
    current = None
    for item in items:
        if item["kind"] != current:
            current = item["kind"]
            out.append("")
            out.append(f"[{KIND.get(current, current)}]")
        extra = f"   (날짜 {item['date']})" if item.get("date") else ""
        out.append(f"  {item['label']} - {item['value']}{extra}")
        out.append(f"      근거 [{clock(item['at_ms'])}] {item['quote']}")
        for line in _flags(item, crossed):
            out.append(f"      ⚠ 다른 모델과 엇갈림: {line}")

    out.append("")
    out.append("━━━━━━━━ 2. 리포트 초안 (의사 말 그대로) ━━━━━━━━")
    draft = result.get("report_draft", {})
    for key, name, note in FIELDS:
        value = draft.get(key)
        out.append("")
        out.append(f"[{name}]  {key}")
        if value:
            out.extend(f"  {line}" for line in str(value).splitlines())
        else:
            out.append(f"  ({note or '없음'})")

    questions = result.get("registered_questions") or []
    if questions:
        out.append("")
        out.append("━━━━━━━━ 보호자 질문 ━━━━━━━━")
        for q in questions:
            out.append(f"  {q['text']}  → {q['state']}")
            if q.get("pair"):
                out.append(f"      답 {q['pair']['answer']}")

    out.append("")
    out.append("━━━━━━━━ 3. 전체 대화 ━━━━━━━━")
    for turn in result.get("transcript", []):
        role = ROLE.get(turn.get("role", ""), turn.get("role", ""))
        out.append(f"[{clock(turn['start_ms'])}] {role:<4} {turn['text']}")

    if crossed:
        out.append("")
        out.append("━━━━━━━━ 4. 두 모델이 엇갈린 자리 ━━━━━━━━")
        out.append("  본문은 첫 번째 모델 것이다. 아래 자리는 녹음을 다시 들어 확인한다.")
        out.extend(f"  {line}" for _, line, _ in crossed)

    details = [d for d in result.get("operations", {}).get("details", []) if d not in {c[1] for c in crossed}]
    if details:
        out.append("")
        out.append("━━━━━━━━ 운영 경고 원문 (관리자용) ━━━━━━━━")
        out.extend(f"  - {d}" for d in details)
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="녹음 파일 또는 결과 JSON")
    parser.add_argument("--out", type=Path, required=True, help="txt 를 둘 폴더")
    parser.add_argument("--department", help="진료과 (녹음일 때)")
    parser.add_argument("--speakers", type=int, help="말한 사람 수 (녹음일 때)")
    parser.add_argument("--date", type=dt.date.fromisoformat, default=dt.date.today(), help="진료일 YYYY-MM-DD")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    pipeline = None
    for path in args.inputs:
        if path.suffix == ".json":
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            if pipeline is None:
                from voice_ai.pipeline import Pipeline, Settings

                pipeline = Pipeline(Settings.from_env())
            result = pipeline.run(path, department=args.department, speakers=args.speakers, consult_date=args.date)
            (args.out / f"{path.stem}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
            )
        target = args.out / f"{path.stem}.txt"
        target.write_text(render(result, source=path.name), encoding="utf-8")
        print(f"{target}  (요약본 {len(result.get('report_summary', []))}항목)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
