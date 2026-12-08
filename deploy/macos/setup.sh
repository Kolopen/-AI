#!/bin/bash
# 맥에서 분석 서버를 돌릴 준비를 한다. 묶음을 푼 뒤 한 번 돌린다.
#
#   tar -xf bodeul-voice-mac.tar -C ~
#   ~/bodeul-voice/code/deploy/macos/setup.sh
#
# 하는 일: 파이썬 가상 환경을 만들고, 고정한 판의 패키지를 깔고, 설정 파일(env)을 만든다.
# 시스템 설정은 건드리지 않는다. 지우려면 ~/bodeul-voice 폴더를 지우면 된다.
set -eu

ROOT=${BODEUL_VOICE_HOME:-$HOME/bodeul-voice}
CODE="$ROOT/code"
MODELS="$ROOT/models"

if [ "${BODEUL_SKIP_OS_CHECK:-0}" != 1 ]; then
  [ "$(uname -s)" = Darwin ] || { echo "맥에서 돌리는 스크립트입니다." >&2; exit 1; }
  [ "$(uname -m)" = arm64 ] || { echo "애플 실리콘(M 계열) 맥이 아닙니다. 패키지를 이 기계용으로 확인하지 않았습니다." >&2; exit 1; }
fi

[ -f "$CODE/pyproject.toml" ] || { echo "코드가 없습니다: $CODE  (묶음을 홈 폴더에 풀었는지 보세요)" >&2; exit 1; }
[ -f "$MODELS/MAIN" ] || { echo "모델이 없습니다: $MODELS  (묶음이 다 풀렸는지 보세요)" >&2; exit 1; }
MAIN_MODEL="$MODELS/$(cat "$MODELS/MAIN")"
[ -d "$MAIN_MODEL" ] || { echo "모델이 없습니다: $MAIN_MODEL" >&2; exit 1; }
COMPARE_MODEL=""
if [ -f "$MODELS/COMPARE" ]; then
  COMPARE_MODEL="$MODELS/$(cat "$MODELS/COMPARE")"
  [ -d "$COMPARE_MODEL" ] || { echo "맞대기 모델이 없습니다: $COMPARE_MODEL" >&2; exit 1; }
fi
for f in segmentation.onnx embedding.onnx; do
  [ -f "$MODELS/diarization/$f" ] || { echo "모델 파일이 없습니다: $MODELS/diarization/$f" >&2; exit 1; }
done

# 파이썬 3.12 이상이 필요하다(녹음을 푸는 패키지의 조건). 맥에 기본으로 든 것은 3.9 다.
PY=""
for candidate in python3.13 python3.12 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
    PY=$(command -v "$candidate")
    break
  fi
done
if [ -z "$PY" ]; then
  cat >&2 <<'MSG'
파이썬 3.12 또는 3.13 이 없습니다. Homebrew 로 깔고 다시 돌리세요:

    brew install python@3.12

Homebrew 가 없으면 https://brew.sh 의 설치 명령을 먼저 돌립니다.
MSG
  exit 1
fi
echo "파이썬: $PY ($("$PY" -V 2>&1))"

if [ ! -x "$ROOT/venv/bin/python" ]; then
  "$PY" -m venv "$ROOT/venv"
fi
"$ROOT/venv/bin/python" -m pip install --quiet --upgrade pip
echo "패키지를 까는 중입니다(몇 분 걸립니다)..."
"$ROOT/venv/bin/python" -m pip install --quiet -c "$CODE/deploy/constraints.txt" -r "$CODE/deploy/requirements.txt"
# 코드만 새로 받아 다시 돌릴 때도 반드시 새 것으로 갈리게 한다.
"$ROOT/venv/bin/python" -m pip install --quiet --no-deps --force-reinstall "$CODE"

mkdir -p "$ROOT/logs" "$ROOT/tmp"
chmod 700 "$ROOT" "$ROOT/tmp" "$ROOT/logs"

ENV_FILE="$ROOT/env"
if [ -f "$ENV_FILE" ]; then
  echo "설정 파일이 이미 있어 그대로 둡니다: $ENV_FILE"
else
  KEY=$(openssl rand -hex 32)
  {
    echo "# 분석 서버 설정. 고친 뒤에는 service.sh restart 로 다시 띄운다."
    echo "VOICE_API_KEY=$KEY"
    echo "VOICE_MODEL=$MAIN_MODEL"
    echo "VOICE_SEGMENTATION=$MODELS/diarization/segmentation.onnx"
    echo "VOICE_EMBEDDING=$MODELS/diarization/embedding.onnx"
    if [ -n "$COMPARE_MODEL" ]; then
      echo "# 맞대기 모델. 켜면 받아 적는 시간이 거의 두 배가 된다. 속도를 재 본 뒤에 켠다."
      echo "# VOICE_COMPARE_MODEL=$COMPARE_MODEL"
    fi
    echo "VOICE_DEVICE=cpu"
    echo "# 아래 둘은 measure.sh 가 알려 주는 값으로 바꾼다."
    echo "VOICE_THREADS=4"
    echo "# VOICE_COMPUTE_TYPE=float32"
    echo "VOICE_PORT=8080"
  } > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "설정 파일을 만들었습니다: $ENV_FILE  (열쇠가 들어 있습니다)"
fi

"$ROOT/venv/bin/python" - <<'PY'
import ctranslate2, faster_whisper, onnxruntime, sherpa_onnx, av
print("깔린 판: ctranslate2", ctranslate2.__version__, "| faster-whisper", faster_whisper.__version__,
      "| onnxruntime", onnxruntime.__version__, "| av", av.__version__)
print("받아 적기에 쓸 수 있는 정밀도(CPU):", ", ".join(sorted(ctranslate2.get_supported_compute_types("cpu"))))
PY

echo
echo "준비됐습니다. 다음은 속도를 재는 것입니다:"
echo "    $CODE/deploy/macos/measure.sh <녹음 파일> --speakers 2"
