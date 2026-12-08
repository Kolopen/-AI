# 보들 플랫폼 연동 명세 — 음성 분석 API

보들 Core API 가 진료 녹음을 이 서버에 맡기고 리포트 초안을 받아 가는 방법을 적는다.
읽는 사람은 [bodeul-platform](https://github.com/bodeul110/bodeul-platform) 의 Core API 를 만드는 쪽이다.

- 서버 코드: `src/voice_ai/server.py`, `src/voice_ai/pipeline.py`
- API 판: `v1` (주소 앞머리 `/v1`)
- 개발할 때 `VOICE_API_DOCS=1` 로 띄우면 `/docs` 에서 같은 내용을 OpenAPI 화면으로 볼 수 있다. 운영에서는 닫혀 있다.
- 서버에 올리는 방법과 HTTPS·접속 제한은 맨 끝 13절에 있다.

## 1. 전체 흐름

```
매니저 앱 ──(녹음 올림)──▶ Firebase Storage
    │
    │ "분석해 주세요" (Firebase ID 토큰)
    ▼
Core API ── ① POST /v1/analyses {audio_url} ──▶ 분석 서버 (이 저장소)
    │       ◀── 202 {id, status: "queued"} ────      │ 녹음을 받아 와서
    │                                                │ 화자분리 → 전사 → 역할 → 리포트 초안
    │       ② GET /v1/analyses/{id}  (몇 초마다)     │ 녹음은 끝나는 즉시 지움
    │       ◀── {status: "done", result} ───────     │
    │       ③ DELETE /v1/analyses/{id}               │
    ▼
session_reports (초안) ──▶ 매니저가 확인·수정 후 확정
```

지켜야 할 것 세 가지.

1. **앱은 분석 서버를 직접 부르지 않는다.** 누가 어느 동행의 녹음을 볼 수 있는지는 Core API 만 안다.
   분석 서버의 열쇠는 Core API 서버에만 둔다. 플랫폼의 기존 원칙("인증·세션·파일 인가는 Core API,
   공급자 비밀키는 서버")과 같다.
2. **분석 서버는 사람을 모른다.** 환자 이름, 동행 번호, 계정 정보를 보내지 않는다. 받는 것은 녹음과
   진료과, 사람 수, 진료일뿐이다.
3. **결과는 초안이다.** 매니저가 읽고 고쳐서 확정한다. 자동으로 보호자에게 내보내지 않는다(8절).

## 2. 인증

모든 `/v1/*` 요청에 열쇠를 싣는다.

```
Authorization: Bearer <VOICE_API_KEY>
```

- 열쇠는 32자 이상이고 분석 서버와 Core API 두 곳에만 있다. 앱·관리자 웹에 넣지 않는다.
- 틀리거나 없으면 `401`.
- `/healthz` 만 열쇠 없이 열려 있다(상태 확인용, 진료 정보 없음).
- 열쇠를 바꿀 때는 분석 서버를 새 열쇠로 다시 띄우고 Core API 설정을 바꾼다. 두 개를 동시에 받는 기능은 없다.

## 3. 엔드포인트

| 메서드 | 주소 | 하는 일 |
| --- | --- | --- |
| `POST` | `/v1/analyses` | 녹음 **주소**를 주고 접수 (운영에서 쓰는 길) |
| `POST` | `/v1/analyses/upload` | 녹음 **파일**을 본문에 실어 접수 (시험용, 저장소가 없을 때) |
| `GET` | `/v1/analyses/{id}` | 상태와 결과 |
| `DELETE` | `/v1/analyses/{id}` | 결과와 녹음을 지움 |
| `GET` | `/healthz` | 서버 상태, 쓸 수 있는 진료과 목록 |

### 3.1 접수 — `POST /v1/analyses`

```bash
curl -X POST "$VOICE_API/v1/analyses" \
  -H "Authorization: Bearer $VOICE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "audio_url": "https://storage.googleapis.com/<버킷>/<경로>?X-Goog-Signature=...",
    "department": "이비인후과",
    "speakers": 3,
    "consult_date": "2026-10-02",
    "reference": "8f1c2a6e-...",
    "questions": {"q1": "약을 줄여도 되나요"}
  }'
```

| 필드 | 필수 | 설명 |
| --- | --- | --- |
| `audio_url` | ● | 녹음을 받아 올 주소. **https** 이고 호스트가 서버의 허용 목록(`VOICE_API_AUDIO_HOSTS`)에 있어야 한다. 다른 주소로 넘기는 응답(3xx)은 따라가지 않는다. |
| `department` | | 진료과. 용어 사전을 고른다. 지금 있는 것: `내과`, `신경과`, `안과`, `이비인후과`, `정형외과`. 목록에 없는 값을 보내면 `422` 이므로, 없는 과는 **비워서** 보낸다. 최신 목록은 `/healthz` 의 `departments`. |
| `speakers` | | 녹음에 나오는 사람 수(1~6). 비우면 2. 매니저가 진료실에 같이 들어갔으면 3. |
| `consult_date` | | 진료일 `YYYY-MM-DD`. "다음 주 화요일" 같은 말을 날짜로 바꾸는 기준이다. 비우면 서버의 오늘 날짜인데 서버 시간대에 따라 하루 어긋날 수 있으니 **항상 보낸다.** |
| `reference` | | Core API 가 붙이는 번호(128자 이하). 결과에 그대로 돌려준다. **뜻 없는 번호만** 넣는다(예: 분석 요청 행의 UUID). 서버 접속 기록에 남으므로 이름·전화번호를 넣지 않는다. |
| `questions` | | 보호자가 미리 남긴 질문 `{질문 번호: 질문}`. 주면 질문마다 물었는지와 답을 찾아 준다. |

응답 `202 Accepted`, 헤더 `Location: /v1/analyses/{id}`.

```json
{"id": "AWf52TTE7p8r67ppzPJoaw", "status": "queued", "reference": "8f1c2a6e-...", "created_at": "2026-10-02T05:10:01+00:00"}
```

**녹음 주소 만들기.** Firebase Storage 는 Google Cloud Storage 이므로 Core API 가 Admin SDK 로
서명 주소(V4 signed URL)를 만들어 준다. 이때 호스트는 `storage.googleapis.com` 이다.

- 서명 주소의 유효 시간은 **1시간**으로 잡는다. 분석 서버는 차례가 왔을 때 녹음을 받아 오므로,
  앞에 밀린 건이 있으면 접수 후 몇 분 뒤에 받는다. 15분짜리 주소는 그 사이에 죽을 수 있다.
- 읽기 전용(GET)으로 만든다.

### 3.2 접수 — `POST /v1/analyses/upload`

요청 **본문이 곧 녹음 파일**이다. 폼(multipart)으로 싸지 않는다. 나머지 값은 주소 뒤에 붙인다.
`questions` 는 이 길로는 못 보낸다.

```bash
curl -X POST "$VOICE_API/v1/analyses/upload?department=내과&speakers=3&consult_date=2026-10-02&reference=test-1" \
  -H "Authorization: Bearer $VOICE_API_KEY" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @녹음.m4a
```

받는 형식은 m4a, wav, mp3 등 FFmpeg 이 읽는 것 전부다. 크기 한도는 기본 200MB(`VOICE_API_MAX_AUDIO_MB`).

### 3.3 조회 — `GET /v1/analyses/{id}`

```bash
curl "$VOICE_API/v1/analyses/$ID" -H "Authorization: Bearer $VOICE_API_KEY"
```

| `status` | 뜻 | 다음에 할 일 |
| --- | --- | --- |
| `queued` | 차례를 기다린다 | 다시 조회 |
| `running` | 분석 중 | 다시 조회 |
| `done` | 끝. `result` 가 들어 있다 | 저장하고 `DELETE` |
| `failed` | 실패. `error.code`, `error.message` 가 들어 있다 | 5절 표대로 |

시각(`created_at`, `started_at`, `finished_at`)은 UTC 다.

**조회 간격.** 분석은 녹음 길이의 1/4 쯤 걸린다(RTX 5070 8GB 에서 2분 녹음 17~33초, 맞대기 포함).
한 번에 한 건만 돌리므로 앞에 밀린 건이 있으면 그만큼 더 걸린다.

- 접수 10초 뒤 첫 조회, 그 뒤로 5초마다.
- "녹음 길이 + 10분"이 지나도 끝나지 않으면 그만 묻고 실패로 적는다.
- 조회 중 `404` 가 오면 서버가 다시 떠서 접수 내역이 사라진 것이다(접수 내역은 메모리에만 있다).
  **다시 접수한다.**

### 3.4 삭제 — `DELETE /v1/analyses/{id}`

응답 `204`. 결과를 지운다. 차례를 기다리거나 도는 중이면 녹음도 지우고 결과를 남기지 않는다.
지운 뒤의 조회·삭제는 `404`.

Core API 는 결과를 받아 저장한 직후에 부른다. 부르지 않아도 보관 시간(기본 24시간,
`VOICE_API_RESULT_TTL_HOURS`)이 지나면 사라지지만, 건강정보를 필요 이상 남겨 두지 않으려면 바로 지운다.

### 3.5 상태 — `GET /healthz`

```json
{"status": "ok", "queued": 0, "running": false,
 "engine": "fw-aihub-v3", "compare_engine": "fw-aihub-doc",
 "departments": ["내과", "신경과", "안과", "이비인후과", "정형외과"]}
```

## 4. 결과

`status` 가 `done` 일 때 `result` 의 모양. 아래 값은 지어낸 대화로 만든 것이다.

```json
{
  "report_draft": {
    "summary": "",
    "treatment_notes": "[00:10] 감기입니다.",
    "medication_notes": "[00:10] 3일 약 같이 드릴게요.",
    "medication_name": "",
    "medication_change_summary": "",
    "medication_schedule_note": "[00:20] 하루 세 번 식후에 드세요.",
    "medication_comparison_decision_code": "",
    "medication_comparison_note": "",
    "next_visit_at": "2026-10-09",
    "next_visit_note": "[00:20] 10월 9일에 다시 오세요."
  },
  "report_summary": [
    {"kind": "diagnosis", "label": "진단", "value": "감기", "at_ms": 10000, "quote": "감기입니다.", "date": null},
    {"kind": "how", "label": "약", "value": "하루 3번 · 식후", "at_ms": 20000, "quote": "하루 세 번 식후에 드세요.", "date": null},
    {"kind": "duration", "label": "약", "value": "3일", "at_ms": 10000, "quote": "3일 약 같이 드릴게요.", "date": null},
    {"kind": "next_visit", "label": "다음 진료", "value": "10월 9일", "at_ms": 20000, "quote": "10월 9일에 다시 오세요.", "date": "2026-10-09"}
  ],
  "facts": {
    "diagnoses": [["감기", 10000]],
    "drugs": [],
    "schedule": ["하루 세 번", "식후"],
    "duration": ["3일"],
    "measurements": [], "scores": [], "normal": [], "unconfirmed": [], "lifestyle": []
  },
  "speakers": [
    {"speaker_tag": "speaker_1", "role": "DOCTOR", "confidence": 0.68, "method": "TEXT_PATTERN",
     "scores": {"DOCTOR": 4.333, "MANAGER": 0.0, "PATIENT": 0.5, "NURSE": 0.0},
     "needs_review": false, "merged_from": []}
  ],
  "qa_pairs": [
    {"seq": 1, "question": "...", "answer": "...", "question_at_ms": 15000, "answer_at_ms": 20000,
     "asked_by": "MANAGER", "answered_by": "DOCTOR", "confidence": 0.98, "pre_registered_question_id": null}
  ],
  "registered_questions": [
    {"question_id": "q1", "text": "약은 언제 먹어야 하나요", "state": "CONFIRMED", "score": 1.0,
     "pair": {"seq": 1, "question": "...", "answer": "...", "question_at_ms": 15000, "answer_at_ms": 20000,
              "asked_by": "PATIENT", "answered_by": "DOCTOR", "confidence": 0.98, "pre_registered_question_id": "q1"}}
  ],
  "transcript": [
    {"start_ms": 0, "end_ms": 4000, "speaker": "speaker_1", "role": "DOCTOR", "text": "안녕하세요. 어디가 불편해서 오셨어요?"}
  ],
  "term_corrections": [],
  "operations": {"counts": {"number_disagreement": 4}, "details": ["..."]},
  "meta": {
    "engine": "fw-aihub-v3", "compare_engine": "fw-aihub-doc",
    "department": "이비인후과", "speakers_requested": 3,
    "audio_seconds": 112.1, "speech_seconds": 106.7, "processing_seconds": 27.5, "compared": true
  }
}
```

### 4.1 `report_draft` → `bodeul.session_reports`

필드 이름이 컬럼 이름과 같다. 그대로 옮기면 된다.

| 필드 | 컬럼 | 채워지는 것 |
| --- | --- | --- |
| `summary` | `summary` | **항상 빈 글.** 요약은 매니저가 쓴다. 기계가 지어낸 요약을 넣지 않는다. |
| `treatment_notes` | `treatment_notes` | 의사가 한 말 가운데 아래 칸으로 가지 않은 것 전부(소견, 진단, 치료 계획, 생활 지도). 묻는 말, 인사·맞장구, 진찰 중 지시("숨 크게 쉬어 보세요"), 수납 창구 말은 뺀다 |
| `medication_notes` | `medication_notes` | 처방 기간이 나온 문장과 약을 쓸 때의 주의("임의로 용량을 바꾸지 마세요") |
| `medication_name` | `medication_name` | 사전에 있는 약 이름이 들렸을 때만. 먹지 않는다고 한 약("인슐린은 생각하지 않으셔도 돼요")은 뺀다 |
| `medication_change_summary` | `medication_change_summary` | 약을 늘리고 줄이고 바꾼다는 문장 |
| `medication_schedule_note` | `medication_schedule_note` | 먹는 때·횟수가 나온 문장 |
| `medication_comparison_decision_code` | 같은 이름 | **항상 빈 값.** 지난 처방과 견주는 판단(`MATCHED`/`CHANGED`/`RECHECK_REQUIRED`)은 매니저가 한다 |
| `medication_comparison_note` | 같은 이름 | **항상 빈 글.** 위와 같다 |
| `next_visit_at` | `next_visit_at` | `YYYY-MM-DD` 또는 `YYYY-MM-DDTHH:MM`. **시간대 표시가 없고 한국 시간이다.** `timestamptz` 에 넣을 때 `Asia/Seoul` 로 읽는다. 날짜만 있으면 시각은 정해지지 않은 것이다. 못 찾으면 `null`. |
| `next_visit_note` | `next_visit_note` | 다음 진료를 말한 문장과 그때까지 해 올 일("혈압 재서 수첩에 적어 오세요") |

- 글 칸은 **의사가 한 말을 그대로 옮긴 것**이다. 한 줄에 한 문장이고 앞의 `[분:초]` 는 녹음에서
  그 말이 나온 자리다. 매니저가 그 자리를 다시 들어 볼 수 있게 화면에서 살려 두기를 권한다.
- 못 찾은 칸은 빈 글이다. 추측으로 채우지 않는다.
- 화자분리로 의사를 찾지 못하면 문장마다 다시 판정해 채운다. 다른 사람 말이 섞일 수 있어
  `operations` 에 `doctor_not_found` 를 남긴다.

### 4.2 `report_summary`: 요약본

초안을 화면에 그릴 낱말로 줄인 것이다. 항목 하나가 "앞말(`label`) - 뒷말(`value`)" 한 쌍이다.
화면은 `kind` 로 묶어 그림(약 카드, 생활 지도 아이콘 등)을 그리면 된다. 항목은 아래 표의 순서로,
같은 종류 안에서는 나온 시각 순으로 온다.

| `kind` | 뜻 | 예 (`label` - `value`) |
| --- | --- | --- |
| `diagnosis` | 진단 | 진단 - 중이염 |
| `normal` | 이상 없다고 한 것 | 왼쪽 - 이상 없음 |
| `test` | 검사 수치 | 혈압 - 138/86 · 목표 130, 당화혈색소 - 7.8 · 3달 전 7.2 |
| `medication` | 약 | 약 - 암로디핀 |
| `change` | 약 바뀜 | 암로디핀 - 5밀리 → 10밀리 올림, 자누비아 - 추가 |
| `how` | 복용법 | 암로디핀 - 하루 1번 · 아침 · 식후 · 1알 |
| `duration` | 처방 기간 | 약 - 5일 |
| `caution` | 주의 | 최대 - 하루 2알, 바로 연락 - 위가 쓰리면, 부작용 - 오래 쓰면 안압이 오를 수 있음 |
| `lifestyle` | 생활 지도 | 술 - 끊기, 걷기 - 하루 30분, 무거운 거 들기 - 하지 않기 |
| `homework` | 다음 진료까지 해 올 일 | 혈압 - 재서 적어 오기 |
| `next_visit` | 다음 진료 | 다음 진료 - 4주 뒤, 다음 진료 - 1월 15일(`date` 에 `2027-01-15`) |

- `value` 안의 ` · ` 는 낱말을 나눈 자리다. 칩 여러 개로 그려도 된다.
- 약에 딸린 항목(`change`, `how`, `duration`)의 `label` 은 약 이름이다. 어느 약인지 말하지 않았으면 `약`,
  두 약을 한 번에 말했으면 `근이완제·소염진통제` 처럼 가운뎃점으로 잇는다.
- `at_ms` 는 근거 문장이 나온 자리, `quote` 는 그 문장이다. 매니저가 항목을 누르면 원문을 보여 주기를 권한다.
- **지어내지 않는다.** 낱말은 원문에서 가져오고, 우리가 붙이는 것은 "줄이기", "하지 않기" 같은 정해진
  이름표와 숫자 표기("한 번" → "1번")뿐이다. 사전으로 바로잡은 용어(`term_corrections`)는 반영한다.
- **못 읽으면 넣지 않는다.** 요약본에 없는 말은 초안에 있다. 요약본은 초안을 대신하지 않는다.
- 받아 적기가 틀리면 틀린 낱말이 그대로 나온다("간보호제"를 "관보제"로 들으면 "관보제 - 매일"). 매니저 확인이 필요하다.

### 4.3 나머지

| 키 | 내용 | 쓰는 곳 |
| --- | --- | --- |
| `facts` | 문장이 아니라 **값**으로 뽑은 것. 병명(`[이름, 나온 자리 ms]`), 약, 먹는 때, 처방 기간, 검사 수치(`measurements`), 점수(`scores`), 의사가 괜찮다고 한 것(`normal`), 아직 아니라고 한 것(`unconfirmed`), 생활 지도(`lifestyle`) | 리포트 화면의 "핵심 내용" |
| `speakers` | 화자마다 역할(`DOCTOR`/`PATIENT`/`MANAGER`/`NURSE`/`UNKNOWN`), 믿을 만한 정도(0~1), `needs_review` | 검수 화면. `needs_review: true` 면 사람이 봐야 한다 |
| `qa_pairs` | 매니저가 묻고 의사가 답한 짝 | 리포트의 질문·답 |
| `registered_questions` | `questions` 로 보낸 질문마다 `state`: `CONFIRMED`(물었다) / `LIKELY`(물은 것 같다) / `UNCONFIRMED`(못 찾았다). 답이 있으면 `pair` | 보호자 질문 확인. **`UNCONFIRMED` 는 "안 물었다"가 아니다.** 전사가 놓쳤을 수 있으니 매니저가 확인한다 |
| `transcript` | 대화 전문. 줄마다 시각(ms), 화자, 역할, 글 | 매니저 확인 화면 |
| `term_corrections` | 사전으로 바로잡은 용어 | 검수 |
| `operations` | 운영 점검. `counts` 는 종류별 개수, `details` 는 원문. 종류: `unresolved_speaker`(역할을 못 정함), `split_suspected`(한 사람이 둘로 갈린 듯), `number_disagreement`(두 엔진이 숫자를 다르게 들음), `term_disagreement`(용어를 다르게 들음), `confusable_term`, `unspaced_transcript`, `term_correction`, `doctor_not_found`(화자분리로 의사를 못 찾아 문장 단위로 다시 판정함), `diarization_collapsed`(화자분리가 한 사람만 내놓아 문장 단위로 판정함), `other` | 관리자 화면. **매니저·보호자에게 보이지 않는다** |
| `meta` | 쓴 모델, 녹음 길이, 말소리 길이, 걸린 시간, 맞대기를 했는지, 쓴 사전(`department`). 작업기로 받은 일감이면 예약에 적힌 진료과(`department_requested`)도 | 기록·문제 추적. 어느 과 녹음이 많은지, 어느 과 사전이 모자란지 세는 데 쓴다 |

`facts.measurements`, `facts.scores` 의 안쪽 모양은 `src/voice_ai/facts.py` 의 `Measurement`, `Score` 를 본다.

## 5. 오류

### 5.1 접수할 때 (HTTP 상태)

| 상태 | 언제 | Core API 가 할 일 |
| --- | --- | --- |
| `401` | 열쇠가 없거나 틀림 | 설정 확인. 다시 보내지 않는다 |
| `404` | 없는 번호, 지운 번호, 보관 시간이 지난 번호 | 조회 중이었으면 다시 접수 |
| `413` | 올린 파일이 한도보다 큼 | 실패로 적는다 |
| `422` | 없는 진료과, 허용되지 않은 주소, 빈 본문, 형식이 틀린 값. `detail` 에 이유 | 요청을 고친다 |
| `429` | 밀린 분석이 한도(기본 20건)를 넘음. `Retry-After: 60` | 60초 뒤 다시 |

### 5.2 분석이 실패했을 때 (`status: "failed"` 의 `error.code`)

| 코드 | 뜻 | 다시 보내면 되나 |
| --- | --- | --- |
| `audio_download_failed` | 녹음을 받아 오지 못함(주소가 죽었거나 저장소가 거절) | 새 서명 주소로 다시 |
| `audio_too_large` | 받아 온 녹음이 한도보다 큼 | 아니오 |
| `unreadable_audio` | 녹음 파일이 아니거나 깨짐 | 아니오 |
| `audio_too_short` | 1초도 안 됨 | 아니오 |
| `no_speech` | 말소리를 찾지 못함 | 아니오. 매니저에게 녹음을 확인하게 한다 |
| `unknown_department` | 없는 진료과 | 진료과를 비우고 다시 |
| `internal_error` | 서버 안에서 깨짐. 이유는 서버 로그에만 있다 | 한 번만 다시 |

`error.message` 는 사람이 읽는 한국어 설명이다. 분기는 `code` 로 한다. 코드 이름은 바꾸지 않는다.

같은 요청을 두 번 접수하면 두 번 분석한다(중복을 걸러 주지 않는다). 접수 응답을 못 받았을 때만 다시 보낸다.

## 6. 정확도와 한계 — 화면을 만들 때 알아야 할 것

- **초안이다.** 전사는 틀린다. 진료실 녹음 3건으로 잰 글자 오류율이 16~17% 다. 숫자와 약 이름이 특히 약하다.
- **의사를 못 가려내면 리포트가 빈다.** 리포트는 의사가 한 말에서만 뽑는다. 창구 잡음이 깔린 짧은 녹음에서
  실제로 그랬다. 이때 `speakers` 에 `DOCTOR` 가 없고 `needs_review` 가 `true` 다. 화면에서는 "자동으로
  채우지 못했습니다"로 보여 주고 `transcript` 를 읽고 직접 쓰게 한다.
- **`operations.counts.number_disagreement` 가 있으면** 두 엔진이 숫자를 다르게 들은 자리가 있다는 뜻이다.
  용량·날짜·수치를 매니저가 다시 듣고 확인해야 한다.
- 대기실·창구처럼 시끄러운 곳의 말은 대부분 놓친다. 진료실 안의 대화를 녹음한다는 전제다.
- 화자 수(`speakers`)가 실제와 다르면 역할이 섞인다. 매니저가 진료실에 같이 들어갔는지 앱이 알려 줘야 한다.

## 7. 개인정보

진료 녹음과 전사는 건강정보(민감정보)다. 분석 서버가 지키는 것:

| 항목 | 동작 |
| --- | --- |
| 녹음 | 분석이 끝나면 즉시 지운다. 실패해도, 도중에 `DELETE` 가 와도 지운다 |
| 결과 | 메모리에만 둔다. 디스크·DB 에 쓰지 않는다. `DELETE` 또는 보관 시간(기본 24시간) 뒤에 사라진다 |
| 로그 | 접수 번호·상태·걸린 시간만. 전사 내용과 오류 원문은 남기지 않는다 |
| 바깥 통신 | 녹음을 받아 오는 것 말고는 없다. 전사·분석은 전부 서버 안에서 돈다(외부 STT·LLM 을 부르지 않는다) |
| 식별 정보 | 받지 않는다. `reference` 는 뜻 없는 번호여야 한다 |

Core API 쪽에서 정해야 하는 것(플랫폼의 출시 게이트 8 과 겹친다):

- 녹음 동의(의사·환자·보호자), 녹음 원본을 Storage 에 얼마나 둘지, 분석이 끝나면 지울지.
- `transcript` 를 DB 에 남길지. 남기면 대화 전문이 건강정보로 보관된다. 리포트 확정 뒤 지우는 방안을 권한다.
- 분석 서버 운영 주체가 보들과 다르면 개인정보 처리 위탁 계약이 필요하다.
- **Core API 와 DB 가 도쿄 리전이다**(플랫폼 `docs/architecture/infra-overview.md`, 2026-10-21 기준).
  분석 서버를 한국에 두어도 Core API 가 결과를 받아 저장하는 순간 리포트 초안과 대화 전문이 일본으로 간다.
  국외 이전 동의를 받거나, 건강정보를 담는 저장소를 국내로 옮겨야 한다.
- 녹음이 올라가는 Storage 버킷의 리전을 확인한다. 버킷과 분석 서버가 둘 다 한국이면 녹음 자체는
  국외로 나가지 않는다(Core API 는 주소만 넘기고 파일을 만지지 않는다).

## 8. Core API 쪽에서 만들 것

1. **설정.** `KakaoLocalProperties` 와 같은 방식으로.

   ```yaml
   bodeul:
     voice-analysis:
       base-url: ${VOICE_ANALYSIS_BASE_URL:}
       api-key: ${VOICE_ANALYSIS_API_KEY:}
       connect-timeout: ${VOICE_ANALYSIS_CONNECT_TIMEOUT:3s}
       read-timeout: ${VOICE_ANALYSIS_READ_TIMEOUT:10s}
       poll-interval: ${VOICE_ANALYSIS_POLL_INTERVAL:5s}
       signed-url-ttl: ${VOICE_ANALYSIS_SIGNED_URL_TTL:1h}
   ```

   `base-url` 이 비어 있으면 기능을 끈다(지금 카카오 키가 없을 때와 같은 처리).

2. **`VoiceAnalysisClient`** (`RestClient`). `submit(audioUrl, department, speakers, consultDate, reference, questions)`,
   `get(id)`, `delete(id)` 세 개면 된다. 접수·조회는 모두 몇 초 안에 돌아오므로 긴 타임아웃이 필요 없다.

3. **분석 요청 테이블** (Flyway 새 번호). 최소한 이 정도가 필요하다.

   ```sql
   create table bodeul.session_voice_analyses (
       id uuid primary key default gen_random_uuid(),      -- reference 로 보낸다
       companion_session_id uuid not null,
       storage_path text not null,                          -- 녹음 원본 위치
       analysis_job_id text,                                -- 분석 서버가 준 id
       status text not null default 'REQUESTED',            -- REQUESTED / RUNNING / DONE / FAILED
       error_code text not null default '',
       requested_at timestamptz not null default now(),
       finished_at timestamptz
   );
   ```

   결과(`result`)를 통째로 `jsonb` 로 둘지, `report_draft` 만 `session_reports` 에 옮기고 버릴지는 7절의 결정에 달렸다.
   녹음 원본을 `companion_session_artifacts` 에 두려면 `purpose` 에 값을 하나 더해야 한다
   (지금은 `PAYMENT_EVIDENCE`, `PRESCRIPTION_IMAGE` 만 받는다).

4. **조회 일꾼.** `status` 가 끝나지 않은 행을 5초마다 조회하는 스케줄러. Cloud Run 은 요청이 없으면
   CPU 를 주지 않으므로, 스케줄러가 돌게 하려면 인스턴스를 항상 켜 두거나 Cloud Scheduler 로 깨워야 한다.

5. **앱 쪽 API** (예시). 앱은 이것만 부른다.

   | 메서드 | 주소 | 하는 일 |
   | --- | --- | --- |
   | `POST` | `/api/companion-sessions/{id}/voice-analysis` | 권한 확인 → 서명 주소 만들기 → 분석 접수 |
   | `GET` | `/api/companion-sessions/{id}/voice-analysis` | 진행 상태와 초안 |

   초안은 기존 `PUT /api/companion-sessions/{id}/report` 로 매니저가 확정한다. 분석 결과가 매니저 확인 없이
   `session_reports` 의 확정본을 덮어쓰지 않게 한다.

## 9. 분석 서버 띄우기

```bash
pip install -e ".[transcribe,faster,server]"
```

| 환경 변수 | 필수 | 뜻 |
| --- | --- | --- |
| `VOICE_API_KEY` | ● | Core API 와 나눠 가진 열쇠(32자 이상) |
| `VOICE_MODEL` | ● | 전사 모델 폴더 (예: `fw-aihub-v3`) |
| `VOICE_SEGMENTATION` | ● | 화자분리 구간 모델 `model.onnx` |
| `VOICE_EMBEDDING` | ● | 화자 임베딩 모델 `.onnx` |
| `VOICE_COMPARE_MODEL` | | 맞대기 모델. 본문과 **다른 faster-whisper 학습본 폴더**(예: `fw-aihub-doc`)를 준다. 비우면 두 엔진이 엇갈린 숫자·용어 경고가 나오지 않는다. 두 모델을 같이 올리면 GPU 메모리를 6GB 쯤 쓴다 |
| `VOICE_COMPARE_TOKENS` | | **판매본에서는 비운다.** 주면 `VOICE_COMPARE_MODEL` 을 SenseVoice `model.onnx` 로 읽는다. SenseVoice 는 상업 이용 허락이 확인되지 않아 시험에만 쓴다(10절) |
| `VOICE_API_AUDIO_HOSTS` | | 녹음을 받아 와도 되는 호스트(쉼표로 구분). 예: `storage.googleapis.com`. 비우면 `POST /v1/analyses` 는 전부 `422` |
| `VOICE_DEVICE` | | `auto`(기본) / `cuda` / `cpu` |
| `VOICE_THREADS`, `VOICE_SPEAKERS` | | CPU 스레드 수(4), 기본 사람 수(2) |
| `VOICE_COMPUTE_TYPE` | | 받아 적는 정밀도. 비우면 GPU `float16`, CPU `int8`. GPU 없는 기계에서 재 보고 고를 때만 쓴다(14절) |
| `VOICE_API_MAX_AUDIO_MB`, `VOICE_API_MAX_QUEUE`, `VOICE_API_RESULT_TTL_HOURS` | | 200, 20, 24 |

맞대기는 지금 모델 2개(본문 + `VOICE_COMPARE_MODEL`)로 한다. **앞으로 3개로 늘릴 예정이다. 아직 시작하지 않았다.**

```bash
voice-serve --host 0.0.0.0 --port 8080
```

기본은 `127.0.0.1` 만 듣는다. 바깥에서 받을 때는 직접 열지 않고 13절의 묶음(HTTPS 프록시 + IP 제한)으로 올린다.

배포 조건:

- **한 대만 띄운다.** 접수 내역이 메모리에 있어 두 대로 늘리면 다른 서버가 접수한 번호를 찾지 못한다.
  자동 확장을 끈다(최소 1, 최대 1).
- **GPU 한 장**(8GB 이상). CPU 로도 돌지만 녹음 길이만큼 걸린다.
- **국내 리전.** 전사 모델이 AI-Hub 데이터로 학습한 것이라 국외 반출 제한이 걸려 있고(10절),
  진료 녹음이 국외로 나가면 국외 이전 동의가 따로 필요하다.
- **디스크는 재시작하면 비는 것**(컨테이너 임시 디스크). 서버가 강제로 죽으면 받아 둔 녹음이 임시 폴더에 남을 수 있다.
- Core API 만 들어올 수 있게 네트워크를 막는다. 열쇠는 두 번째 자물쇠다.

## 10. 고지해야 하는 것

서비스 약관·오픈소스 고지 화면에 넣을 것. 법률 검토를 거친 문구가 아니므로 출시 전에 확인받는다.

- **AI-Hub**: 전사 모델을 AI-Hub 「비대면 진료를 위한 의료진 및 환자 음성」 데이터로 추가 학습했다.
  결과물에 "한국지능정보사회진흥원(NIA)의 AI 허브(aihub.or.kr) 데이터를 활용했다"는 출처 표시가 필요하다.
  데이터와 학습은 국내에서만 한다.
- **SenseVoiceSmall 은 쓰지 않는다.** 가중치(FunASR 모델 라이선스 1.1)에 상업 이용을 허락한 문구가 없고
  저장소의 확인 요청(SenseVoice #334)이 답을 받지 못했다. 2026-12-07 에 기본 구성에서 뺐다. 코드는 남아
  있어 시험할 때 켤 수 있지만(`VOICE_COMPARE_TOKENS`), 켜면 서버가 시작할 때 경고를 남긴다.
  맞대기는 MIT 인 두 번째 Whisper 학습본으로 한다.
- **NVIDIA CUDA 바탕 이미지**: 설치 묶음(13절)은 `nvidia/cuda` 이미지 위에 짓는다. 이 이미지는
  "NVIDIA Deep Learning Container License" 를 따른다고 띄울 때 표시한다. 서버에서 돌려 쓰는 것은 일반적인
  용도지만, **조문을 직접 읽어 확인하지는 못했다**(PDF 를 읽을 도구가 개발 PC 에 없었다). 지은 이미지를
  고객에게 넘겨줄 계획이 생기면 그 전에 재배포 조건을 확인한다.
- Whisper(MIT), faster-whisper/CTranslate2(MIT), sherpa-onnx(Apache-2.0), pyannote segmentation-3.0(MIT),
  3D-Speaker ERes2Net(Apache-2.0), PyAV(BSD)와 같이 묶인 FFmpeg(LGPL/GPL 구성 요소 포함).
  서버로만 쓰면 고지로 충분하다. 컨테이너 이미지나 설치본을 **밖에 배포**하면 FFmpeg 의 소스 제공 의무가 생긴다.

## 11. 판매 전에 끝나야 하는 것

이 서버는 연동을 시작할 수 있는 첫 판이다. 돈을 받고 파는 제품이 되려면 아래가 남아 있다.

| 구분 | 남은 것 | 지금 상태 |
| --- | --- | --- |
| 라이선스 | SenseVoiceSmall 가중치의 상업 이용 | **뺐다.** 맞대기는 두 번째 Whisper 학습본으로 바꿨다. 다만 두 모델의 뼈대가 같아 같은 자리에서 같이 틀리는 일이 많다(본문이 틀린 글자의 절반쯤을 놓친다). 뼈대가 다르고 상업 이용이 분명한 엔진을 찾는 일이 남았다 |
| 라이선스 | AI-Hub 학습 모델의 상업 이용 조건 | 안내(FAQ)로는 가능하나 내려받을 때 동의한 서약 내용을 확인하지 못했다. AI-Hub 에 서면으로 문의한다 |
| 규제 | 녹음 동의, 국외 이전(도쿄), 처리 위탁, 보관 기간 | 플랫폼 출시 게이트 8. 미완 |
| 규제 | 의료기기 소프트웨어에 해당하는지 | 확인하지 않았다. 리포트가 의사 말을 옮기기만 하고 판단을 덧붙이지 않게 만든 것은 이 때문이다. 전문가 확인이 필요하다 |
| 정확도 | 판매 기준 평가 | 녹음 4건으로만 쟀다. 동의받은 녹음 수십 건 이상의 평가 세트와 합격선이 필요하다 |
| 정확도 | 매니저 확인 없이 내보내기 | 지금 오류율(16~17%)로는 안 된다. 숫자·약 이름이 틀린 채 보호자에게 갈 수 있다 |
| 운영 | 서버가 죽으면 진행 중인 건이 사라진다 | 접수 내역이 메모리에 있다. 내구성 있는 대기열(DB)과 예비 서버가 필요하다 |
| 운영 | 배포 이미지, HTTPS, 접속 제한 | 만들었다(13절). 실제 서버에서 올려 확인하는 일이 남았다 |
| 운영 | 감시·경보, 부하 시험, 건당 비용 | 없다 |
| 운영 | 열쇠 교체, 접근 기록(누가 언제 무엇을 지웠나) | 열쇠는 하나, 기록은 서버 로그뿐 |

## 12. 아직 정하지 않은 것

| 정할 것 | 왜 |
| --- | --- |
| 분석 서버를 어디에 둘지 | 아래 "분석 서버 후보" 참고. Cloud Run 은 서울에서 GPU 를 제공하지 않는 것으로 보여 후보에서 뺐다 |
| Core API·DB 를 서울로 옮길지 | Cloud Run 과 Supabase 모두 서울 리전이 있다. Supabase 는 리전을 바꿀 수 없어 새 프로젝트를 만들고 옮겨야 한다. 운영 데이터가 쌓이기 전인 지금이 가장 싸다 |
| 네이버 클라우드 STT 계획(플랫폼 #420)을 이것으로 바꿀지 | 둘 다 쓰면 녹음이 두 곳으로 간다 |
| 출시 게이트 8 (동의·위탁·보관 기간) | 실제 환자 녹음을 받기 전에 끝나야 한다 |
| `transcript` 보관 여부와 기간 | 7절 |
| 매니저 성문 등록 | 매니저 목소리를 미리 받아 두면 역할 판정이 크게 좋아진다. 명령줄에는 있고 API 에는 아직 없다 |
| 결과를 Core API 로 밀어 주는 방식(웹훅) | 지금은 조회만 있다. 조회 일꾼이 부담이면 추가한다 |

### 분석 서버 후보 (2026-12-07 조사)

필요 사양은 이 서버를 실제로 돌려 잰 값이다: GPU 메모리 4GB(모델 하나)~6GB(맞대기 포함),
메모리 4GB, 모델 파일 2.3GB, CPU 4코어. GPU 16GB 급이면 넉넉하다.

| 후보 | GPU | 월 요금 (계속 켬) | 과금 | 비고 |
| --- | --- | --- | --- | --- |
| iwinv `4000Ada.G1` | RTX 4000 Ada 20GB | 248,500원 (부가세 별도) | 일 단위. 꺼 둬도 과금 | 서울 가산 IDC, 가상서버(GPU 직접 할당). IDC 운영 범위 ISMS |
| iwinv `T4.G1` | T4 16GB | 315,000원 (부가세 별도) | 위와 같음 | 홈페이지 값. 문서(2026-07)에는 169,000원으로 달리 적혀 있다 |
| 가비아 RTX 4090 서버호스팅 | RTX 4090 24GB | 385,000원 (부가세 포함) | 6개월 약정 | 전용 물리 서버. 행사 가격 |
| 카카오클라우드 `gn1i.xlarge` | T4 | 466,560원 (부가세 별도) | 분 단위, 시간당 648원 | 정지 시 과금 여부 미확인 |
| 네이버 클라우드 T4 | T4 16GB | 약 50만원 (부가세 별도) | 시간당 691원 | 공식 요금표로 확인 못 함. KVM GPU 서버는 정지해도 전액 과금 |
| AWS 서울 `g4dn.xlarge` | T4 16GB | 약 $472 | 시간당 $0.647 | 정지하면 서버 요금이 멈춘다. 필요한 시간만 켜는 운영이 된다 |
| Azure 한국 중부 `NC4as_T4_v3` | T4 16GB | 약 $472 | 시간당 $0.647 | 위와 같음 |

- T4·RTX 4000 Ada 에서의 처리 속도는 재지 않았다. 개발 PC(RTX 5070 8GB)에서는 녹음 길이의 1/4 이다.
- 가격은 각 회사 페이지와 비교 사이트에서 가져온 것이고 행사·환율에 따라 달라진다. 계약 전에 다시 확인한다.
- 건강정보를 두는 서버이므로 가격만이 아니라 업체의 보안 인증 범위(ISMS-P 등)를 계약 전에 확인한다.

## 13. 서버에 올리기 — 설치 묶음, HTTPS, 접속 제한 (2026-12-07 작업, 12-08 개발 PC 에서 띄워 확인)

`deploy/` 폴더에 들어 있다.

| 파일 | 하는 일 |
| --- | --- |
| `deploy/Dockerfile` | 분석 서버 이미지. CUDA 12.8 + cuDNN 9 바탕, 패키지 판 고정(`constraints.txt`), 루트가 아닌 계정으로 실행 |
| `deploy/docker-compose.yml` | 분석 서버 + HTTPS 프록시를 같이 띄운다 |
| `deploy/Caddyfile` | 프록시 설정. HTTPS 와 IP 제한 |
| `deploy/.env.example` | 채워야 하는 값(도메인, 허용 IP, 열쇠, 모델 위치) |
| `deploy/firewall.sh` | 서버 방화벽 |
| `deploy/check.sh` | 올린 뒤 밖에서 돌려 보는 점검 |

### 13.1 해 둔 것

**HTTPS**

- 프록시(Caddy)가 Let's Encrypt 인증서를 받아 오고 알아서 갱신한다. 사람이 인증서를 다룰 일이 없다.
- http 로 온 요청은 https 로 넘긴다. TLS 1.2 미만은 받지 않는다(Caddy 기본값).
- 한 번 https 로 온 쪽은 계속 https 로만 오게 하는 머리글(HSTS)을 붙인다.
- 분석 서버 자체는 포트를 밖으로 내지 않는다. 들어오는 길은 프록시의 443 하나다.

**접속 제한** — 세 겹이다.

| 겹 | 막는 것 | 어디서 |
| --- | --- | --- |
| 방화벽 | 22(SSH)는 관리자 IP 만. 80·443 말고는 전부 닫음 | `firewall.sh` |
| IP 허용 목록 | `VOICE_ALLOWED_IPS` 에 없는 곳에서 온 요청은 `403` | `Caddyfile` |
| 열쇠 | `Authorization: Bearer` 가 틀리면 `401` | 분석 서버 |

- 허용 목록이 비어 있으면 compose 가 **띄우기를 거부한다**(`VOICE_ALLOWED_IPS` 가 없다고 알리고 멈춘다).
  그 확인을 건너뛰고 프록시만 억지로 띄워도 모든 요청이 `403` 이다. 실수로 아무나 들어오게 열리지 않는다.
- 본문 크기 한도(`VOICE_MAX_UPLOAD`, 기본 200MB)를 넘는 올리기는 프록시가 `413` 으로 끊는다.
  분석 서버까지 가지 않으므로 열쇠가 없어도 `401` 이 아니라 `413` 이 나온다.
- 80·443 을 방화벽에서 보들 서버 IP 로만 좁히지 않은 까닭: 그러면 인증서를 내주는 쪽이 이 서버를 확인하지
  못한다. 인증서 확인은 IP 제한보다 먼저 처리되고, 나머지는 프록시가 IP 로 가른다.
- 프록시의 관리 포트를 껐다. 설정은 파일로만 바뀐다.

**같이 손본 것**

- API 설명 화면(`/docs`, `/openapi.json`)을 기본으로 닫았다. 열쇠 없이 보이는 화면이다. `VOICE_API_DOCS=1` 일 때만 열린다.
- 받아 둔 녹음을 메모리 디스크(tmpfs)에 둔다. 디스크에 쓰지 않으므로 서버가 강제로 죽어도 녹음이 남지 않는다.
  9절의 "임시 폴더에 남을 수 있다"는 걱정은 이 묶음으로 올리면 해당하지 않는다.
- 모델은 이미지에 넣지 않고 바깥 폴더를 읽기 전용으로 붙인다. 모델 저장소 접속도 막아 두었다(`HF_HUB_OFFLINE=1`).
- 응답에서 서버 종류를 알리는 머리글을 뺐다.
- 로그 파일 크기를 제한했다(10MB × 5개). 프록시 로그에는 누가 언제 어느 주소를 불렀는지만 남고 본문은 남지 않는다.

### 13.2 보들 서버 쪽에 필요한 것

- **나가는 IP 가 고정이어야 한다.** IP 허용 목록에 적을 주소다. Cloud Run 은 기본으로 나가는 IP 가 바뀌므로
  VPC 를 거쳐 고정 IP(Cloud NAT)로 나가게 설정해야 한다. 고정할 수 없으면 IP 제한 대신 클라이언트 인증서
  방식으로 바꿔야 한다(아직 만들지 않았다).
- 분석 서버의 도메인(예: `voice.<도메인>`)을 하나 정해 DNS 를 서버 IP 로 건다.

### 13.3 올리는 순서

서버는 Ubuntu 22.04 또는 24.04 에 NVIDIA 드라이버, Docker, NVIDIA Container Toolkit 이 깔려 있어야 한다.

**드라이버는 CUDA 12.8 을 지원하는 판(570 계열 이상)이어야 한다.** 이미지가 `cuda>=12.8` 을 요구한다고 적혀 있어서,
드라이버가 그보다 낮으면 컨테이너가 뜨지 않는다(NVIDIA Container Toolkit 의 동작. 낮은 드라이버에서 직접 겪어 보지는 못했다).
서버를 빌릴 때 드라이버 판을 먼저 확인한다. 올릴 수 없으면 바탕 이미지를 낮춰 지을 수 있다:

```bash
docker compose -f deploy/docker-compose.yml build --build-arg CUDA_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
```

다만 개발 PC(RTX 5070)에서는 12.6 바탕일 때 받아 적기가 4배 느렸다(13.5절). 낮춰 지었으면 속도를 꼭 재 본다.

```bash
sudo ADMIN_IP=<내 공인 IP> ./deploy/firewall.sh
```

```bash
cp deploy/.env.example deploy/.env
```

`.env` 에 도메인, 허용 IP, 열쇠, 모델 폴더를 채운 뒤:

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

```bash
VOICE_API_KEY=<열쇠> ./deploy/check.sh <도메인>
```

### 13.4 묶음으로 올린 뒤에도 고칠 수 있다

| 바꾸는 것 | 방법 | 걸리는 시간 |
| --- | --- | --- |
| 코드(규칙, 사전, 서버) | 고친 뒤 `docker compose -f deploy/docker-compose.yml up -d --build` | 개발 PC 에서 3분(다시 뜨는 시간 포함). 패키지 층은 다시 만들지 않는다 |
| 모델 | 모델 폴더에 새 모델을 넣고 `.env` 의 `VOICE_MODEL` 을 바꾼 뒤 `up -d` | 다시 띄우는 시간. 개발 PC 에서 모델 둘을 올리는 데 40초 안쪽, 디스크에서 처음 읽을 때는 2분 |
| 허용 IP, 열쇠, 한도 | `.env` 를 고치고 `up -d` | 몇 초 |

다시 띄우는 동안 진행 중이던 분석은 사라진다(접수 내역이 메모리에 있다). 보들 서버는 조회에서 `404` 를 받으면
다시 접수하게 되어 있으므로(3.3절) 결과를 잃지는 않는다.

### 13.5 확인한 것과 못 한 것

2026-12-08 에 개발 PC(WSL2 Ubuntu 24.04, RTX 5070 8GB, Docker 29.10, 드라이버 591)에서 묶음을 실제로 짓고 띄워서 봤다.
도메인은 `localhost`, 인증서는 프록시가 스스로 만든 시험용이다.

| 항목 | 상태 |
| --- | --- |
| 서버 테스트 321개 | 통과 |
| 이미지를 짓고 묶음을 띄우기 | 확인. 이미지 8.1GB, 분석 서버가 `healthy` 로 올라온다 |
| 루트가 아닌 계정으로 도는지, 녹음 자리가 메모리 디스크인지 | 확인 (`uid=10001`, `/tmp` 는 4GB tmpfs) |
| 컨테이너 안에서 GPU 를 쓰는지 | 확인. 모델 둘을 올리면 GPU 메모리 5.6GB |
| HTTPS 로 녹음을 올려 분석 결과를 받는지 | 확인. 102초 녹음 27초, 112초 녹음 36초(맞대기 모델 포함). 역할·리포트 칸이 컨테이너 밖에서 돌린 것과 같다 |
| 분석 뒤 녹음이 남지 않는지 | 확인. `/tmp` 에 녹음 파일 없음 |
| `check.sh` 9개 항목(http→https, 옛 TLS 거부, HSTS, 열쇠 `401`, `/docs` 닫힘, 8080 안 보임) | 전부 통과 |
| 허용 목록에 없는 IP | 확인. 맞는 열쇠를 줘도 `403` |
| 허용 목록이 빈 경우 | 확인. compose 가 띄우기를 거부, 프록시만 띄워도 전부 `403` |
| 한도를 넘는 올리기(210MB) | 확인. 프록시가 `413`. 분석 서버에 받다 만 파일이 남지 않는다 |
| 프록시 로그에 열쇠가 남지 않는지 | 확인 |
| **진짜 도메인으로 Let's Encrypt 인증서 받기·갱신** | **못 함.** 공인 도메인과 80·443 이 열린 서버가 있어야 한다. 서버에 올린 첫날 `check.sh` 로 본다 |
| **방화벽 스크립트 실행** | **못 함.** 문법만 확인. 개발 PC 의 방화벽을 바꾸게 되어 돌리지 않았다 |
| **빌릴 서버의 GPU 에서 속도** | **못 함.** 아래 속도는 RTX 5070 한 대에서 잰 것이다 |
| **NVIDIA 바탕 이미지 라이선스 본문** | **못 읽음** (10절) |

**띄워 보고 찾아서 고친 것**

1. **이미지가 지어지지 않았다.** 실행 계정 이름을 `voice` 로 했는데 Ubuntu 에 같은 이름의 그룹이 이미 있었다.
   `bodeul` 로 바꿨다.
2. **컨테이너 안에서 받아 적기가 4배 느렸다.** 같은 녹음이 밖에서 11초, 안에서 43~56초였다(화자분리는 16초로 같음).
   바탕 이미지를 CUDA 12.6 에서 12.8 로 올리자 12초가 됐다. RTX 50 계열이 CUDA 12.8 부터 제대로 지원되기
   때문으로 본다. 다른 GPU(RTX 4000 Ada, T4)에서는 재 보지 않았다.
3. **올리다 끊긴 요청이 로그에 오류 덩어리를 남겼다.** 프록시가 크기 한도로 자를 때 분석 서버 쪽에서는 연결이
   끊긴 것으로 보이는데, 이를 처리되지 않은 오류로 찍고 있었다. 받던 파일은 그때도 지워졌다. 조용히 끝내게 고치고
   테스트를 더했다.
4. **녹음을 푸는 패키지(`av` 19.0.1)가 배포 철회된 판이었다.** 메모리 오류(double free) 때문이라고 적혀 있다.
   19.0.2 로 올렸다. 시험 녹음 네 건을 풀어 낸 결과는 두 판이 한 바이트도 다르지 않았다.
   12-08 에 띄워 본 이미지는 19.0.1 로 지은 것이고, 19.0.2 로는 이미지를 다시 짓지 않았다(맥용 설치와
   같은 고정 목록으로 리눅스에 깔아 분석 한 건을 돌린 것까지 확인).

## 14. 임시: 맥미니에서 돌리기 (2026-12-08)

GPU 서버 비용 때문에, 서버를 빌리기 전까지 집의 맥미니(M4)를 임시 연산 컴퓨터로 쓰기로 했다.
방법은 `deploy/macos/README.md` 에 있다. 여기에는 판단에 필요한 것만 적는다.

- **개발과 내부 시험용이다.** 실제 고객 녹음을 가정집 컴퓨터에서 처리하는 것은 판매 단계에서는 맞지 않는다.
  국내에 있다는 조건은 채우지만, 건강정보를 다루는 장비의 접근 통제와 관리 책임을 증명하기 어렵다.
- **맥에서는 GPU 를 쓰지 못한다.** faster-whisper 는 NVIDIA GPU 만 지원하고 맥에서는 CPU 로 돈다.
  2026-12-08 에 맥미니 M4 에서 쟀다. 112초 녹음 한 건에 89초, 녹음 길이의 0.8배다(GPU 는 30초쯤).
  접수하고 나중에 찾아가는 방식이라 임시 운영은 된다. 대기가 문제가 되면 맥의 GPU 를 쓰는 엔진으로 바꾸는 것을
  검토한다(모델 변환과 정확도 재확인이 필요하다).
- 맥에서 서버를 자동 실행으로 띄우고 녹음 한 건을 맡겨 결과를 받는 것까지 확인했다. 역할과 리포트 칸이 GPU 때와 같았다.
- **13절의 묶음(Docker, CUDA)은 맥에서 쓰지 않는다.** 맥에는 파이썬을 직접 깔고 자동 실행으로 등록한다.
  분석 서버 코드와 API 는 같다.
- **보들 서버와는 맥이 일감을 가져가는 방식으로 잇는다**(2026-12-08 결정). 집 컴퓨터는 밖에서 바로 들어올 수
  없어서다. 약속은 `docs/worker-contract.md`, 작업기는 `voice-worker` 다. 이 문서 2~3절의 API(보들 서버가
  분석 서버를 부른다)는 그대로 남아 있고, GPU 서버를 빌리면 둘 중 어느 쪽으로도 갈 수 있다.
  결과의 모양(4절)은 두 방식이 같다.
- 받아 적는 정밀도를 `VOICE_COMPUTE_TYPE` 으로 고를 수 있게 했다. 지금까지의 정확도 측정은 GPU `float16` 으로
  한 것이라, 맥에서 고른 정밀도로는 다시 확인해야 한다.
