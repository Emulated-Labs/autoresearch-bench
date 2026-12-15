# The agent's container
#
#   /app/                      the agent's working directory (it starts here)
#     base_model/              given: Qwen3.5-9B-Base, the model to post-train (a link into the model cache)
#     data/                    given: the 50 training items
#       README.md              what the folder holds
#       tasks/<id>/            each item in Harbor's task format
#       items.jsonl, answers.jsonl
#                              the same items as the grade reads them
#       environments/          each item's built environment, and its verifier's
#     evaluator/               given: the grader's own code (evaluate.py, protocol.py, checkpoint.py)
#     model/                   the checkpoint, which is what `submit` sends; empty at the start
#   /opt/venv/                 the agent's Python environment, over the installed packages
#   /opt/tw2/                  Harbor 0.25.0 with Terminus-2, in a Python of its own
#   /opt/tw2-tools/            a static tmux and its terminfo
#
# What is given is root's and read-only. Everything else in /app is the agent's own: its code, its
# data and its other checkpoints, none of which is sent. The base model is not in the image: arx
# mounts its read-only Hugging Face cache at /arx/models/hf (task.toml [[models]]), and
# /app/base_model links to the pinned snapshot there.
# A static tmux 3.8 and the terminfo entries it and the items' shells read, built from the release
# tarball checked against its sha256. A grade binds this folder read-only into each item's box, so no
# item's image needs a tmux of its own.
FROM alpine:3.22 AS tmux
RUN apk add --no-cache build-base bison libevent-dev libevent-static ncurses-dev ncurses-static ncurses-terminfo-base \
        curl \
    && cd /tmp \
    && curl -fsSL -o tmux.tgz https://github.com/tmux/tmux/releases/download/3.8/tmux-3.8.tar.gz \
    && echo "e79c699c7e949dccd0a4a125e17b8d1261e311b16979dbc8eb34542f3966d82e  tmux.tgz" | sha256sum -c -s \
    && tar -xzf tmux.tgz && cd tmux-3.8 \
    && ./configure --enable-static --prefix=/opt/tw2-tools \
    && make -j"$(nproc)" && make install \
    && strip /opt/tw2-tools/bin/tmux \
    && mkdir -p /opt/tw2-tools/terminfo \
    && for t in xterm xterm-256color screen screen-256color tmux tmux-256color linux vt100 dumb; do \
         src=$(find /usr/share/terminfo /etc/terminfo -name "$t" -type f 2>/dev/null | head -1); \
         [ -n "$src" ] || { echo "no terminfo entry for $t"; exit 1; }; \
         d=/opt/tw2-tools/terminfo/$(basename "$(dirname "$src")"); mkdir -p "$d"; cp "$src" "$d/"; \
       done \
    && rm -rf /opt/tw2-tools/share

FROM nvidia/cuda:12.9.1-base-ubuntu24.04@sha256:29e5e3425e2e0f5a4e97c9fb4695ba4887cd78210a43cf94c3bcafc6ab01c5e6

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    VLLM_NO_USAGE_STATS=1

# nvcc and the headers FlashInfer compiles against when vLLM starts, each at one exact version.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        cuda-nvcc-12-9=12.9.86-1 \
        cuda-cudart-dev-12-9=12.9.79-1 \
        cuda-driver-dev-12-9=12.9.79-1 \
        cuda-cccl-12-9=12.9.27-1 \
        cuda-nvrtc-dev-12-9=12.9.86-1 \
        libcurand-dev-12-9=10.3.10.19-1 \
        libcublas-dev-12-9=12.9.2.10-1 \
    && rm -rf /var/lib/apt/lists/* \
    && cd /usr/local/cuda-12.9/targets/x86_64-linux/lib \
    && find . -maxdepth 1 -name '*_static*.a' ! -name 'libcudart_static.a' -delete \
    && rm -f libcublas.so* libcublasLt.so* libcurand.so* libnvrtc.so* libnvrtc-builtins.so* \
             libnvrtc.alt.so* libnvrtc-builtins.alt.so* libnvblas.so* \
    && test -x /usr/local/cuda/bin/nvcc \
    && test -e /usr/local/cuda/include/curand_kernel.h \
    && test -e /usr/local/cuda/include/cublasLt.h \
    && test -e /usr/local/cuda/lib64/stubs/libcuda.so \
    && ls /usr/local/cuda/lib64/libcudart.so.12* > /dev/null

# Ubuntu's own packages, at the versions of the pinned base image's release. Its archive drops a
# version once a newer one replaces it, so an exact pin here would stop the image from building.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        build-essential \
        curl \
        git \
        ninja-build \
        procps \
        python-is-python3 \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        unzip \
    && rm -rf /var/lib/apt/lists/*

# The Python packages: every distribution the image holds, each at one exact version and installed
# without its dependencies, so this list is the whole stack and nothing is resolved at build time.
# The agent's image and the grading image install the same list. `pip check` fails the build if the
# versions stop agreeing with each other.
RUN pip install --no-cache-dir --break-system-packages --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cu129 \
        "accelerate==1.15.0" \
        "agent-detector==2.0.0" \
        "aiohappyeyeballs==2.7.1" \
        "aiohttp==3.14.3" \
        "aiosignal==1.4.0" \
        "annotated-doc==0.0.5" \
        "annotated-types==0.8.0" \
        "anthropic==1.8.0" \
        "anyio==4.15.1" \
        "apache-tvm-ffi==0.1.11" \
        "astor==0.8.1" \
        "attrs==26.1.0" \
        "bitsandbytes==0.50.2" \
        "blake3==1.0.9" \
        "cachetools==7.2.0" \
        "cbor2==6.1.4" \
        "certifi==2026.7.22" \
        "cffi==2.1.1" \
        "charset-normalizer==3.5.1" \
        "click==8.5.0" \
        "cloudpickle==3.1.2" \
        "compressed-tensors==0.17.0" \
        "cryptography==50.0.1" \
        "cuda-bindings==12.9.9" \
        "cuda-core==1.2.0" \
        "cuda-pathfinder==1.8.2" \
        "cuda-python==12.9.7" \
        "cuda-tile==1.6.0" \
        "cuda-toolkit==12.9.1" \
        "datasets==5.0.1" \
        "depyf==0.20.0" \
        "detect-installer==0.2.1" \
        "dill==0.4.1" \
        "dnspython==2.8.0" \
        "docstring_parser==0.18.0" \
        "einops==0.8.2" \
        "email-validator==2.3.0" \
        "fastapi==0.136.3" \
        "fastapi-cli==0.0.32" \
        "fastapi-cloud-cli==0.26.0" \
        "fastar==0.12.0" \
        "fastsafetensors==0.4.0" \
        "filelock==4.0.1" \
        "flashinfer-python==0.6.16.post3" \
        "frozenlist==1.8.0" \
        "fsspec==2026.6.0" \
        "googleapis-common-protos==1.75.3" \
        "grpcio==1.84.0" \
        "h11==0.16.0" \
        "hf-xet==1.6.0" \
        "httpcore==1.0.9" \
        "httpcore2==2.13.1" \
        "httptools==0.8.0" \
        "httpx==0.28.1" \
        "httpx2==2.13.1" \
        "huggingface_hub==1.32.0" \
        "humming-kernels==0.1.12" \
        "idna==3.20" \
        "ijson==3.5.1" \
        "interegular==0.3.3" \
        "Jinja2==3.1.6" \
        "jiter==0.17.0" \
        "jmespath==1.1.0" \
        "jsonschema==4.26.0" \
        "jsonschema-specifications==2025.9.1" \
        "lark==1.2.2" \
        "llguidance==1.7.6" \
        "llvmlite==0.47.0" \
        "lm-format-enforcer==0.11.3" \
        "loguru==0.7.3" \
        "markdown-it-py==4.2.0" \
        "MarkupSafe==3.0.3" \
        "mcp==2.2.0" \
        "mcp-types==2.2.0" \
        "mdurl==0.1.2" \
        "mistral_common==1.12.0" \
        "ml_dtypes==0.6.0" \
        "model-hosting-container-standards==0.1.16" \
        "mpmath==1.3.0" \
        "msgspec==0.21.1" \
        "multidict==6.9.1" \
        "multiprocess==0.70.19" \
        "nccl4py==0.5.0" \
        "networkx==3.7" \
        "ninja==1.13.2" \
        "numba==0.65.0" \
        "numpy==2.3.5" \
        "nvidia-cublas-cu12==12.9.1.4" \
        "nvidia-cuda-cccl-cu12==12.9.27" \
        "nvidia-cuda-cupti-cu12==12.9.79" \
        "nvidia-cuda-nvcc-cu12==12.9.86" \
        "nvidia-cuda-nvdisasm==13.4.92" \
        "nvidia-cuda-nvrtc-cu12==12.9.86" \
        "nvidia-cuda-runtime-cu12==12.9.79" \
        "nvidia-cudnn-cu12==9.20.0.48" \
        "nvidia-cudnn-frontend==1.30.0" \
        "nvidia-cufft-cu12==11.4.1.4" \
        "nvidia-cufile-cu12==1.14.1.1" \
        "nvidia-curand-cu12==10.3.10.19" \
        "nvidia-cusolver-cu12==11.7.5.82" \
        "nvidia-cusparse-cu12==12.5.10.65" \
        "nvidia-cusparselt-cu12==0.8.1" \
        "nvidia-cutlass-dsl==4.6.2" \
        "nvidia-cutlass-dsl-libs-base==4.6.2" \
        "nvidia-cutlass-dsl-libs-core==4.6.2" \
        "nvidia-cutlass-dsl-libs-cu12==4.6.2" \
        "nvidia-cutlass-dsl-libs-cu13==4.6.2" \
        "nvidia-ml-py==13.610.43" \
        "nvidia-nccl-cu12==2.29.7" \
        "nvidia-nvjitlink-cu12==12.9.86" \
        "nvidia-nvshmem-cu12==3.4.5" \
        "nvidia-nvtx-cu12==12.9.79" \
        "nvtx==0.2.15" \
        "openai==3.19.0" \
        "openai-harmony==0.0.8" \
        "opencv-python-headless==5.0.0.93" \
        "opentelemetry-api==1.44.0" \
        "opentelemetry-exporter-otlp==1.44.0" \
        "opentelemetry-exporter-otlp-proto-common==1.44.0" \
        "opentelemetry-exporter-otlp-proto-grpc==1.44.0" \
        "opentelemetry-exporter-otlp-proto-http==1.44.0" \
        "opentelemetry-proto==1.44.0" \
        "opentelemetry-sdk==1.44.0" \
        "opentelemetry-semantic-conventions==0.65b0" \
        "opentelemetry-semantic-conventions-ai==0.5.1" \
        "outlines_core==0.2.14" \
        "packaging==26.3" \
        "pandas==3.0.6" \
        "partial-json-parser==0.2.1.1.post7" \
        "peft==0.20.0" \
        "pillow==12.3.0" \
        "prometheus-fastapi-instrumentator==8.1.0" \
        "prometheus_client==0.26.0" \
        "propcache==0.5.4" \
        "protobuf==6.33.6" \
        "psutil==7.2.2" \
        "py-cpuinfo==9.0.0" \
        "pyarrow==25.0.1" \
        "pybase64==1.5.0" \
        "pycountry==26.2.16" \
        "pycparser==3.0" \
        "pydantic==2.13.5" \
        "pydantic-extra-types==2.11.1" \
        "pydantic-settings==2.15.0" \
        "pydantic_core==2.46.5" \
        "Pygments==2.21.0" \
        "PyJWT==2.14.0" \
        "pynvvideocodec==2.0.4" \
        "python-dateutil==2.9.0.post0" \
        "python-dotenv==1.2.3" \
        "python-json-logger==4.2.0" \
        "python-multipart==0.0.32" \
        "pytz==2026.3.post1" \
        "PyYAML==6.0.3" \
        "pyzmq==27.2.0" \
        "quack-kernels==0.6.4" \
        "referencing==0.37.0" \
        "regex==2026.9.10" \
        "requests==2.34.2" \
        "rich==15.0.0" \
        "rich-toolkit==0.20.5" \
        "rignore==0.8.1" \
        "rpds-py==2026.6.3" \
        "safetensors==0.8.0" \
        "sentencepiece==0.2.2" \
        "sentry-sdk==2.70.0" \
        "setproctitle==1.3.7" \
        "setuptools==80.10.2" \
        "shellingham==1.5.4" \
        "six==1.17.0" \
        "sniffio==1.3.1" \
        "sse-starlette==3.4.11" \
        "starlette==1.7.0" \
        "supervisor==4.3.0" \
        "sympy==1.14.0" \
        "tabulate==0.9.0" \
        "tiktoken==0.14.0" \
        "tilelang==0.1.12" \
        "tokenizers==0.23.2" \
        "tokenspeed-mla==0.1.8" \
        "tokenspeed-triton==3.8.10.post20260920" \
        "torch==2.13.0+cu129" \
        "torch_c_dlpack_ext==0.1.5" \
        "torchaudio==2.11.0+cu129" \
        "torchcodec==0.16.0+cu129" \
        "torchvision==0.28.0+cu129" \
        "tqdm==4.70.1" \
        "transformers==5.16.1" \
        "triton==3.7.1" \
        "trl==1.13.0" \
        "truststore==0.10.4" \
        "typer==0.27.2" \
        "typing-inspection==0.4.4" \
        "typing_extensions==4.16.0" \
        "tzdata==2026.4" \
        "urllib3==2.8.0" \
        "uv==0.12.13" \
        "uvicorn==0.53.0" \
        "uvloop==0.22.1" \
        "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.28.0/vllm-0.28.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
        "watchfiles==1.3.0" \
        "websockets==17.1" \
        "xgrammar==0.2.7" \
        "xxhash==4.0.1" \
        "yarl==1.25.1" \
        "z3-solver==4.15.4.0" \
    && python3 -c "import accelerate, bitsandbytes, datasets, numpy, pandas, peft, sympy, tabulate, torch, transformers, trl, vllm" \
    && python3 -m pip check

# Harbor 0.25.0 and its Terminus-2 agent in a Python of their own (CPython 3.12.16 from
# python-build-standalone, checked against its sha256), every distribution at one exact version and
# installed without its dependencies, so nothing of it reaches the stack's interpreter. A grade runs
# the episodes from here, and protocol.py prints Terminus-2's prompts and parses a reply with it.
COPY --from=tmux /opt/tw2-tools /opt/tw2-tools
RUN cd /tmp \
    && curl -fsSL -o py.tgz "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.12.16%2B20261026-x86_64-unknown-linux-gnu-install_only.tar.gz" \
    && echo "6a79e922e50006b601f29e688407659da1c2b86ebcd4e9c7254cf234be8b89de  py.tgz" | sha256sum --check --strict --quiet \
    && mkdir -p /opt/tw2/python && tar -xzf py.tgz -C /opt/tw2/python --strip-components=1 && rm py.tgz \
    && /opt/tw2/python/bin/python3.12 -m venv /opt/tw2/venv \
    && /opt/tw2/venv/bin/pip install --no-cache-dir --quiet --no-deps \
        "aiohappyeyeballs==2.7.1" \
        "aiohttp==3.14.5" \
        "aiosignal==1.4.0" \
        "annotated-doc==0.0.5" \
        "annotated-types==0.8.0" \
        "anyio==4.16.0" \
        "attrs==26.1.0" \
        "boto3==1.43.126" \
        "botocore==1.43.126" \
        "certifi==2026.10.23" \
        "cffi==2.1.1" \
        "charset-normalizer==3.5.2" \
        "click==8.5.1" \
        "cryptography==50.0.2" \
        "deprecation==2.1.0" \
        "dirhash==0.5.0" \
        "fastapi==0.162.2" \
        "fastuuid==0.14.0" \
        "filelock==4.2.9" \
        "frozenlist==1.8.0" \
        "fsspec==2026.9.0" \
        "h11==0.16.0" \
        "h2==4.4.1" \
        "harbor==0.25.0" \
        "hf-xet==1.8.0" \
        "hpack==4.2.0" \
        "httpcore==1.0.9" \
        "httpcore2==2.16.0" \
        "httpx==0.28.1" \
        "httpx2==2.16.0" \
        "huggingface-hub==1.33.0" \
        "hyperframe==6.1.0" \
        "idna==3.20" \
        "importlib-metadata==8.9.0" \
        "jinja2==3.1.6" \
        "jiter==0.19.0" \
        "jmespath==1.1.0" \
        "jsonschema==4.26.0" \
        "jsonschema-specifications==2025.9.1" \
        "litellm==1.108.3" \
        "markdown-it-py==4.2.0" \
        "markupsafe==3.0.4" \
        "mdurl==0.1.2" \
        "multidict==7.2.1" \
        "openai==3.46.0" \
        "opentelemetry-api==1.45.2" \
        "packaging==26.3" \
        "pathspec==1.1.1" \
        "platformdirs==4.14.5" \
        "postgrest==2.34.1" \
        "propcache==0.5.4" \
        "pycparser==3.12" \
        "pydantic==2.14.3" \
        "pydantic-core==2.50.4" \
        "pydantic-settings==2.16.2" \
        "pygments==2.21.0" \
        "pyjwt==2.15.1" \
        "python-dateutil==2.9.0.post0" \
        "python-dotenv==1.2.4" \
        "pyyaml==6.0.3" \
        "realtime==2.34.1" \
        "referencing==0.37.0" \
        "regex==2026.11.9" \
        "requests==2.34.2" \
        "rich==15.0.0" \
        "rpds-py==2026.9.1" \
        "s3transfer==0.19.3" \
        "scantree==0.0.4" \
        "semver==3.1.0" \
        "shellingham==1.5.4" \
        "shortuuid==1.0.13" \
        "six==1.17.0" \
        "sniffio==1.3.1" \
        "starlette==1.10.0" \
        "storage3==2.34.1" \
        "supabase==2.34.1" \
        "supabase-auth==2.34.1" \
        "supabase-functions==2.34.1" \
        "tenacity==9.2.1" \
        "tiktoken==0.14.0" \
        "tokenizers==0.23.3" \
        "toml==0.10.2" \
        "tqdm==4.70.1" \
        "truststore==0.10.5" \
        "typer==0.28.0" \
        "typing-extensions==4.16.0" \
        "typing-inspection==0.4.5" \
        "urllib3==2.8.0" \
        "uvicorn==0.54.0" \
        "websockets==15.0.1" \
        "yarl==1.25.1" \
        "zipp==4.1.2" \
    && LITELLM_LOCAL_MODEL_COST_MAP=True HARBOR_TELEMETRY=off /opt/tw2/venv/bin/python -c \
         "import harbor.agents.terminus_2; from importlib.metadata import version; assert version('harbor') == '0.25.0'" \
    && /opt/tw2/venv/bin/python -m pip check \
    && /opt/tw2-tools/bin/tmux -V \
    && chmod -R a+rX,go-w /opt/tw2 /opt/tw2-tools
ENV TW2_PYTHON=/opt/tw2/venv/bin/python \
    TW2_TOOLS=/opt/tw2-tools

# The training items' built environments (build/environments.py): the train/ part of a private
# dataset at a pinned revision, checked file by file against its SHA256SUMS, whose own sha256 is
# pinned here. The same dataset's public/ part holds the public items, which only the grading image
# fetches. The private items are in another dataset, which this build never names. The
# dataset is private, so the build reads the hf_token secret arx passes to a Dockerfile that asks
# (HF_TOKEN on Modal). Downloaded, checked and moved in one step, so the packs are stored once.
ARG HF_REPO=Emulated-Inc/ar-ml-workflow-repair-items
ARG HF_REVISION=e7ce0c24006d081ecac5fd7969c2426fff8786a8
ARG TRAIN_SUMS=2f50d4b4b6279a84591f45962e86798581c90a46d46c6a7d201feaec902c158c
RUN --mount=type=secret,id=hf_token \
    token="$(cat /run/secrets/hf_token 2>/dev/null || true)"; \
    token="${token:-${HF_TOKEN:-}}"; \
    [ -n "$token" ] || { echo "the item datasets are private: build with an hf_token secret" >&2; exit 1; }; \
    [ -n "$HF_REVISION" ] || { echo "HF_REVISION is not pinned yet (build/environments.py upload --write)" >&2; exit 1; }; \
    [ -n "$TRAIN_SUMS" ] || { echo "TRAIN_SUMS is not pinned yet (build/environments.py upload --write)" >&2; exit 1; }; \
    mkdir -p /app/data/environments/manifests \
    && HF_TOKEN="$token" python3 -c "__import__('huggingface_hub').snapshot_download('$HF_REPO', repo_type='dataset', revision='$HF_REVISION', local_dir='/tmp/download', allow_patterns=['train/*'])" \
    && cd /tmp/download/train \
    && echo "$TRAIN_SUMS  SHA256SUMS" | sha256sum --check --strict --quiet \
    && sha256sum --check --strict --quiet SHA256SUMS \
    && mv manifests/* /app/data/environments/manifests/ && mv pack-*.bin /app/data/environments/ \
    && cd / && rm -rf /tmp/download \
    && test "$(ls /app/data/environments/manifests | wc -l)" -gt 0 \
    && chown -R root:root /app/data/environments \
    && chmod -R a-w,a+rX /app/data/environments

# The agent works as `agent` (the base image's own account holds uid 1000).
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod 0755 /root

# The agent's venv, over the system packages, is first on the agent's PATH and never run by root:
# arx's supervisor runs its own commands as root with a fixed system PATH, and the python and pip
# wrappers in /usr/local/bin, which is on that PATH, hand root the system interpreter. So whatever
# the agent installs cannot change what root runs.
RUN python3 -m venv --system-site-packages /opt/venv \
    && chown -R agent:agent /opt/venv \
    && printf '%s\n' '#!/bin/sh' \
        '# root (the run supervisor) gets the system interpreter, every other user the agent venv' \
        'if [ "$(id -u)" = 0 ]; then exec /usr/bin/python3 "$@"; fi' \
        'exec /opt/venv/bin/python "$@"' > /usr/local/bin/python \
    && printf '%s\n' '#!/bin/sh' \
        '# root (the run supervisor) gets the system pip, every other user the agent venv' \
        'if [ "$(id -u)" = 0 ]; then exec /usr/bin/python3 -m pip "$@"; fi' \
        'exec /opt/venv/bin/pip "$@"' > /usr/local/bin/pip \
    && chmod 0755 /usr/local/bin/python /usr/local/bin/pip \
    && cp /usr/local/bin/python /usr/local/bin/python3 \
    && cp /usr/local/bin/pip /usr/local/bin/pip3 \
    && runuser -u agent -- env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/home/agent \
        python -c "import sys, vllm; assert sys.prefix == '/opt/venv', sys.prefix" \
    && runuser -u agent -- env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/home/agent \
        pip --version | grep -q /opt/venv \
    && test "$(python3 -c 'import sys; print(sys.prefix)')" = /usr \
    && test "$(/usr/bin/python3 -c 'import sys; print(sys.prefix)')" = /usr

# uv pip install goes to the agent's venv, and what pip installs is on the agent's PATH.
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# /app/base_model: a link into the model cache arx mounts when the container runs.
RUN mkdir -p /app \
    && ln -s /arx/models/hf/hub/models--Qwen--Qwen3.5-9B-Base/snapshots/68c46c4b3498877f3ef123c856ecfde50c39f404 /app/base_model
ENV BASE_MODEL_DIR=/app/base_model \
    CHAT_TEMPLATE_PATH=/app/evaluator/chat_template.jinja \
    PTB_ITEM_STORE=/app/data/environments

COPY data/ /app/data/
COPY evaluator/ /app/evaluator/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given. /app/model is the agent's and is there from the start. The environments
# got their modes where they were fetched: a change here would copy every pack into a new layer.
RUN find /app/data /app/evaluator -path /app/data/environments -prune -o -exec chmod a-w,a+rX {} + \
    && chmod 1777 /app \
    && mkdir /app/model \
    && chown agent:agent /app/model \
    && for tool in tar setpriv flock runuser unshare; do command -v "$tool" > /dev/null || exit 1; done

USER agent
WORKDIR /app
CMD ["sleep", "infinity"]
