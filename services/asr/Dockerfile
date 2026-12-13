# whisper.cpp ASR + Silero VAD server
# Build: models are mounted, not baked in.
ARG CUDA_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG WHISPER_REF=master
ARG GGML_CUDA=1
ARG CUDA_ARCHITECTURES=86
ARG BUILD_JOBS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
      git build-essential cmake ca-certificates libcurl4-openssl-dev libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/ggml-org/whisper.cpp /src \
    && cd /src && git checkout ${WHISPER_REF}

RUN cd /src \
    && cmake -B build -DGGML_CUDA=${GGML_CUDA} \
       -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
       -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
       -DWHISPER_CURL=0 -DWHISPER_SDL2=OFF \
    && cmake --build build -j"${BUILD_JOBS}" --target whisper-server

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
