"""리포트 초안이 꼭 담아야 할 말을 담는지 잰다.

    python3 scripts/eval_report.py            # dev 와 holdout 둘 다
    python3 scripts/eval_report.py dev --show  # 초안도 같이 본다

합성 대본(tests/fixtures/report_eval)을 완벽한 전사로 넣는다. 받아 적기와 화자분리를
빼고 리포트를 만드는 규칙만 재는 것이다. 진짜 녹음의 점수는 이보다 낮다.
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

from voice_ai.analyze import analyze_chunks  # noqa: E402

CASES = ROOT / "tests" / "fixtures" / "report_eval"
CONSULT_DATE = dt.date(2026, 12, 8)
LINE = re.compile(r"^\s*(의사|환자|보호자|매니저)\s*:\s*(.+)$")
FIELDS = (
    "treatment_notes",
    "medication_name",
    "medication_schedule_note",
    "medication_notes",
    "medication_change_summary",
    "next_visit_note",
    "anywhere",
)


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def chunks_from_script(path: Path) -> list[dict]:
    tags: dict[str, str] = {}
    chunks, clock = [], 0
    for line in path.read_text().splitlines():
        match = LINE.match(line)
        if not match:
            continue
        role, text = match.groups()
        tag = tags.setdefault(role, f"speaker_{len(tags):02d}")
        length = max(2000, len(text) * 180)
        chunks.append({"speaker": tag, "start_ms": clock, "end_ms": clock + length, "raw_text": text})
        clock += length + 500
    return chunks


def _item_matches(item: dict, kind: str, label: str | None, value: str | None, *, exact: bool = False) -> bool:
    if item["kind"] != kind:
        return False
    if label is not None and squash(label) not in squash(item["label"]):
        return False
    if value is None:
        return True
    if exact:
        return squash(value) == squash(item["value"])
    return squash(value) in squash(item["value"])


def score_summary(spec: dict, items: list[dict]) -> dict:
    """요약본: 정답 항목마다 종류가 같고 앞말·뒷말에 그 말이 든 항목이 있는지 본다."""
    wanted = spec.get("summary", [])
    missing = [w for w in wanted if not any(_item_matches(item, *w) for item in items)]
    # 금지 항목의 뒷말은 똑같아야 걸린다. "진통제"를 막아도 "소염진통제"는 괜찮다.
    forbidden = [
        f for f in spec.get("summary_forbid", []) if any(_item_matches(item, *f, exact=True) for item in items)
    ]
    return {"got": len(wanted) - len(missing), "want": len(wanted), "missing": missing,
            "forbidden": forbidden, "items": len(items)}


def score(case: Path, *, show: bool) -> dict:
    spec = json.loads(case.with_suffix(".json").read_text())
    result = analyze_chunks(chunks_from_script(case), department=spec["department"], consult_date=CONSULT_DATE)
    draft = result["report_draft"]
    texts = {key: squash(value) for key, value in draft.items() if isinstance(value, str)}
    everything = "".join(texts.values())

    row: dict = {"name": f"{case.parent.name}/{case.stem}", "fields": {}, "forbidden": []}
    for field in FIELDS:
        wanted = spec["expect"].get(field, [])
        if not wanted:
            continue
        haystack = everything if field == "anywhere" else texts.get(field, "")
        found = [w for w in wanted if squash(w) in haystack]
        row["fields"][field] = (len(found), len(wanted), [w for w in wanted if w not in found])
    row["forbidden"] = [phrase for phrase in spec.get("forbid", []) if squash(phrase) in everything]
    expected_at = spec.get("next_visit_at")
    row["next_visit_at"] = (draft.get("next_visit_at") or None) == expected_at, draft.get("next_visit_at"), expected_at
    row["lines"] = sum(len(v.splitlines()) for v in draft.values() if isinstance(v, str) and v)
    roles = {s["speaker_tag"]: s["role"] for s in result["speakers"]}
    row["doctor_found"] = "DOCTOR" in roles.values()
    row["summary"] = score_summary(spec, result["report_summary"])

    if show:
        print(f"\n######## {row['name']}  역할 {roles}")
        for key, value in draft.items():
            if value not in ("", None):
                print(f"--- {key}\n{value}")
        print("--- 요약본")
        for item in result["report_summary"]:
            print(f"  {item['kind']:<11} {item['label']} - {item['value']}")
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="*", default=["dev", "holdout"])
    parser.add_argument("--show", action="store_true", help="초안도 찍는다")
    parser.add_argument("--missing", action="store_true", help="빠진 말도 찍는다")
    args = parser.parse_args(argv)

    for name in args.sets:
        rows = [score(case, show=args.show) for case in sorted((CASES / name).glob("*.txt"))]
        totals: dict[str, list[int]] = {}
        print(f"\n== {name} ({len(rows)}건)")
        for row in rows:
            parts = []
            for field, (got, want, missing) in row["fields"].items():
                totals.setdefault(field, [0, 0])
                totals[field][0] += got
                totals[field][1] += want
                parts.append(f"{field.replace('medication_', 'med_')} {got}/{want}")
            ok, got_at, want_at = row["next_visit_at"]
            parts.append(f"날짜 {'○' if ok else '×'}")
            if row["forbidden"]:
                parts.append(f"금지 {len(row['forbidden'])}")
            if not row["doctor_found"]:
                parts.append("의사 못 찾음")
            print(f"  {row['name']:<28} " + " | ".join(parts))
            if args.missing:
                for field, (_, _, missing) in row["fields"].items():
                    if missing:
                        print(f"      빠짐 {field}: {missing}")
                if row["forbidden"]:
                    print(f"      금지어: {row['forbidden']}")
                if not ok:
                    print(f"      날짜: {got_at} (기대 {want_at})")
        got = sum(t[0] for t in totals.values())
        want = sum(t[1] for t in totals.values())
        print("  칸별: " + ", ".join(f"{f} {g}/{w}" for f, (g, w) in totals.items()))
        dates = sum(r["next_visit_at"][0] for r in rows)
        forbidden = sum(len(r["forbidden"]) for r in rows)
        lines = sum(r["lines"] for r in rows)
        print(f"  합계: 담음 {got}/{want} ({got / want:.0%}) | 날짜 {dates}/{len(rows)} | 금지어 {forbidden} | 초안 줄 수 {lines}")
        s_got = sum(r["summary"]["got"] for r in rows)
        s_want = sum(r["summary"]["want"] for r in rows)
        s_bad = sum(len(r["summary"]["forbidden"]) for r in rows)
        s_items = sum(r["summary"]["items"] for r in rows)
        print(f"  요약본: 맞힘 {s_got}/{s_want} ({s_got / s_want:.0%}) | 금지 {s_bad} | 항목 수 {s_items}")
        if args.missing:
            for row in rows:
                for w in row["summary"]["missing"]:
                    print(f"      요약 빠짐 {row['name']}: {w}")
                for f in row["summary"]["forbidden"]:
                    print(f"      요약 금지 {row['name']}: {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
