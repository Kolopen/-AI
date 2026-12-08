#!/usr/bin/env bash
# 맥으로 옮길 묶음을 만든다. 이 PC(모델이 있는 곳)에서 돌린다.
#
#   ./deploy/macos/pack.sh /mnt/e/bodeul-voice-mac.tar
#   WITH_COMPARE=1 ./deploy/macos/pack.sh /mnt/e/bodeul-voice-mac.tar   # 맞대기 모델도 넣는다
#   CODE_ONLY=1 ./deploy/macos/pack.sh /mnt/e/bodeul-voice-code.tar     # 코드만. 모델은 이미 옮겼을 때
#
# 들어가는 것: 코드(.gitignore 에 걸리는 것은 빼므로 녹음·전사는 들어가지 않는다)와 모델.
# 묶음에는 AI-Hub 자료로 학습한 모델이 들어 있다. 클라우드 드라이브나 메신저로 보내지 말고
# USB 나 집 안 네트워크로 옮긴다.
set -euo pipefail

OUT=${1:?묶음을 만들 경로를 주세요. 예: /mnt/e/bodeul-voice-mac.tar}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${VOICE_MODEL:-/mnt/e/voice-models/fw-aihub-v3}
COMPARE=${VOICE_COMPARE_MODEL:-/mnt/e/voice-models/fw-aihub-doc}
SEGMENTATION=${VOICE_SEGMENTATION:-$HOME/voice-models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx}
EMBEDDING=${VOICE_EMBEDDING:-$HOME/voice-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx}

CODE_ONLY=${CODE_ONLY:-0}
if [ "$CODE_ONLY" != 1 ]; then
  [ -d "$MODEL" ] || { echo "모델 폴더가 없습니다: $MODEL" >&2; exit 1; }
  for f in "$SEGMENTATION" "$EMBEDDING"; do
    [ -f "$f" ] || { echo "모델 파일이 없습니다: $f" >&2; exit 1; }
  done
fi

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/bodeul-voice/code"

# 코드: 추적 중인 파일과 아직 커밋하지 않은 새 파일. 무시 목록에 걸리는 것은 빠진다.
(cd "$REPO" && git ls-files -co --exclude-standard -z | tar -cf - --null -T -) | tar -xf - -C "$STAGE/bodeul-voice/code"

# 실수로 녹음이 섞이면 여기서 멈춘다.
if find "$STAGE/bodeul-voice/code" -type f \( -name '*.m4a' -o -name '*.wav' -o -name '*.mp3' \) | grep -q .; then
  echo "코드 폴더에 녹음 파일이 섞였습니다. 묶음을 만들지 않습니다." >&2
  exit 1
fi

if [ "$CODE_ONLY" = 1 ]; then
  # 맥에 풀면 code 폴더만 덮어쓴다. 모델, 가상 환경, 설정 파일(env)은 그대로 남는다.
  tar -cf "$OUT" -C "$STAGE" bodeul-voice
  echo "만들었습니다: $OUT ($(du -h "$OUT" | cut -f1), 코드만)"
  exit 0
fi

mkdir -p "$STAGE/bodeul-voice/models/diarization"
cp "$SEGMENTATION" "$STAGE/bodeul-voice/models/diarization/segmentation.onnx"
cp "$EMBEDDING" "$STAGE/bodeul-voice/models/diarization/embedding.onnx"

# 모델 폴더 이름은 그대로 둔다. 분석 결과에 어느 모델로 돌렸는지가 이 이름으로 남는다.
# 어느 것이 본문이고 어느 것이 맞대기인지는 작은 파일에 적어 둔다.
MAIN_NAME=$(basename "$MODEL")
echo "$MAIN_NAME" > "$STAGE/bodeul-voice/models/MAIN"
if [ "${WITH_COMPARE:-0}" = 1 ]; then
  [ -d "$COMPARE" ] || { echo "맞대기 모델 폴더가 없습니다: $COMPARE" >&2; exit 1; }
  COMPARE_NAME=$(basename "$COMPARE")
  [ "$COMPARE_NAME" != "$MAIN_NAME" ] || { echo "본문과 맞대기 모델의 폴더 이름이 같습니다." >&2; exit 1; }
  echo "$COMPARE_NAME" > "$STAGE/bodeul-voice/models/COMPARE"
fi

# 큰 모델은 복사하지 않고 제자리에서 바로 묶는다.
ARGS=(-C "$STAGE" bodeul-voice -C "$(dirname "$MODEL")" --transform "s#^$MAIN_NAME#bodeul-voice/models/$MAIN_NAME#" "$MAIN_NAME")
if [ "${WITH_COMPARE:-0}" = 1 ]; then
  ARGS+=(-C "$(dirname "$COMPARE")" --transform "s#^$COMPARE_NAME#bodeul-voice/models/$COMPARE_NAME#" "$COMPARE_NAME")
fi
tar -cf "$OUT" "${ARGS[@]}"

echo "만들었습니다: $OUT ($(du -h "$OUT" | cut -f1))"
echo "들어 있는 것:"
tar -tf "$OUT" | awk -F/ 'NF>=3 && $3 != "" {print "  " $1 "/" $2 "/" $3}' | sort -u | head -40
