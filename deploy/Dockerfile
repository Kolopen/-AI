# 보들 음성 분석 서버.
#
#   docker compose -f deploy/docker-compose.yml up -d --build
#
# 모델은 이미지에 넣지 않는다. 바깥 폴더를 읽기 전용으로 붙인다. 모델을 바꿀
# 때 이미지를 다시 만들 필요가 없고, AI-Hub 로 학습한 가중치가 이미지에 실려
# 돌아다니지 않는다.
#
# CTranslate2 4.x 는 CUDA 12 와 cuDNN 9 를 찾는다. 이 바탕 이미지에 둘 다 있다.
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # 모델은 붙여 준 폴더에서만 읽는다. 모델 저장소에 접속하지 않게 막아 둔다.
    HF_HUB_OFFLINE=1 \
    HOME=/tmp

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app

# 의존 패키지를 먼저 깐다. 코드만 고쳤을 때는 이 층을 다시 만들지 않으므로
# 다시 짓는 데 몇 초면 된다. 판은 시험한 것으로 못 박는다.
COPY deploy/constraints.txt deploy/requirements.txt ./deploy/
RUN pip install -c deploy/constraints.txt -r deploy/requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# 루트로 돌리지 않는다. 녹음을 받아 여는 프로그램이다.
# 이름을 voice 로 하면 안 된다. Ubuntu 에 같은 이름의 그룹이 이미 있다.
RUN useradd --system --uid 10001 --no-create-home bodeul
USER bodeul

EXPOSE 8080
CMD ["voice-serve", "--host", "0.0.0.0", "--port", "8080"]
