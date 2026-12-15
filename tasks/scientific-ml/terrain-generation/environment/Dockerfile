# The agent's container
#
#   /app/                      the agent's working directory (it starts here)
#     data/                    given, read-only: the training tiles and their README
#       train/<n>.tif          one tile per grid cell, 2048 x 2048 float32 metres
#       cells.csv              every training cell's id and bounds
#       README.md              the data dictionary
#     evaluator/               given, read-only: the grader's measuring code (FID, conditioning,
#                              copy check, the sampling harness) and evaluate.py to run it here
#     terrain-diffusion/       given, read-only: the Terrain Diffusion code (MIT), without weights
#     model/                   what `submit` sends: the agent's sample.py and weights, empty at the start
#   /opt/venv/                 the agent's Python environment, over the installed packages
#   /opt/torch/                the Inception weights the FID uses
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
FROM nvidia/cuda:12.9.1-base-ubuntu24.04@sha256:29e5e3425e2e0f5a4e97c9fb4695ba4887cd78210a43cf94c3bcafc6ab01c5e6

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_HOME=/opt/torch \
    WANDB_MODE=disabled \
    HF_HUB_OFFLINE=1

# Ubuntu's own packages, at the versions of the pinned base image's release. Its archive drops a
# version once a newer one replaces it, so an exact pin here would stop the image from building.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        procps \
        python-is-python3 \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

# The Python packages: every distribution the image holds, each at one exact version and installed
# without its dependencies, so this list is the whole stack and nothing is resolved at build time.
# The agent's image and the grading image install the same list, so a model trained and sampled
# in one is sampled by the same stack in the other. `pip check` fails the build if the versions
# stop agreeing with each other.
RUN pip install --no-cache-dir --break-system-packages --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        "accelerate==1.16.0" \
        "affine==3.0.1" \
        "aiohappyeyeballs==2.6.1" \
        "aiohttp==3.12.7" \
        "aiosignal==1.3.2" \
        "annotated-types==0.8.0" \
        "anyio==4.16.0" \
        "attrs==26.1.0" \
        "cartopy==0.26.0" \
        "catalogue==2.0.10" \
        "certifi==2026.11.20" \
        "charset-normalizer==3.5.3" \
        "click==8.5.1" \
        "confection==0.1.5" \
        "contourpy==1.4.0" \
        "cwevals==0.0.1b3" \
        "cycler==0.12.1" \
        "diffusers==0.43.0" \
        "distro==1.9.0" \
        "easydict==1.15" \
        "ema-pytorch==0.8.3" \
        "filelock==4.3.3" \
        "fonttools==4.69.1" \
        "frozenlist==1.6.0" \
        "fsspec==2026.9.0" \
        "global-land-mask==1.0.0" \
        "h11==0.16.0" \
        "h5py==3.16.0" \
        "hf-xet==1.8.0" \
        "httpcore==1.0.9" \
        "httpcore2==2.18.0" \
        "httpx==0.29.0" \
        "httpx2==2.18.0" \
        "huggingface_hub==2.6.0" \
        "idna==3.21" \
        "imagecodecs==2026.11.11" \
        "imageio==2.38.2" \
        "importlib_metadata==10.2.0" \
        "infinite-tensor==0.4.0" \
        "Jinja2==3.1.6" \
        "kiwisolver==1.5.1" \
        "lazy-importer==0.1.0" \
        "lazy-loader==0.6" \
        "lightning-utilities==0.15.3" \
        "llvmlite==0.50.0" \
        "lpips==0.1.4" \
        "MarkupSafe==3.0.4" \
        "matplotlib==3.11.2" \
        "mpmath==1.3.0" \
        "multidict==6.4.4" \
        "networkx==3.7" \
        "numba==0.68.1" \
        "numpy==2.2.6" \
        "nvidia-cublas-cu12==12.8.4.1" \
        "nvidia-cuda-cupti-cu12==12.8.90" \
        "nvidia-cuda-nvrtc-cu12==12.8.93" \
        "nvidia-cuda-runtime-cu12==12.8.90" \
        "nvidia-cudnn-cu12==9.10.2.21" \
        "nvidia-cufft-cu12==11.3.3.83" \
        "nvidia-cufile-cu12==1.13.1.3" \
        "nvidia-curand-cu12==10.3.9.90" \
        "nvidia-cusolver-cu12==11.7.3.90" \
        "nvidia-cusparse-cu12==12.5.8.93" \
        "nvidia-cusparselt-cu12==0.7.1" \
        "nvidia-nccl-cu12==2.27.3" \
        "nvidia-nvjitlink-cu12==12.8.93" \
        "nvidia-nvtx-cu12==12.8.90" \
        "opentelemetry-api==1.46.1" \
        "opentelemetry-exporter-otlp-proto-common==1.46.1" \
        "opentelemetry-proto==1.46.1" \
        "opentelemetry-sdk==1.46.1" \
        "opentelemetry-semantic-conventions==0.67b1" \
        "packaging==26.4" \
        "pillow==13.0.0" \
        "platformdirs==4.14.9" \
        "propcache==0.3.1" \
        "protobuf==7.36.2" \
        "psutil==7.2.2" \
        "pydantic_core==2.50.5" \
        "pydantic==2.14.4" \
        "pyfastnoiselite==0.0.6" \
        "pyparsing==3.3.3" \
        "pyproj==3.8.0" \
        "pyshp==3.1.11" \
        "python-dateutil==4.0.0" \
        "PyYAML==6.0.4" \
        "rasterio==1.5.2" \
        "regex==2026.12.2" \
        "requests==2.34.2" \
        "safetensors==0.8.0" \
        "schedulefree==1.4.1" \
        "scikit-image==0.26.0" \
        "scipy==1.18.1" \
        "shapely==2.2.0" \
        "sniffio==1.3.1" \
        "srsly==2.5.6" \
        "sympy==1.14.0" \
        "tifffile==2026.11.26" \
        "torch-fidelity==0.3.0" \
        "torch==2.8.0+cu128" \
        "torchmetrics==1.9.0" \
        "torchvision==0.23.0+cu128" \
        "tqdm==4.70.1" \
        "triton==3.4.0" \
        "truststore==0.10.5" \
        "typing_extensions==4.16.0" \
        "typing-inspection==0.4.5" \
        "tzdata==2026.6" \
        "urllib3==2.8.0" \
        "wandb==0.31.3" \
        "xxhash==4.1.0" \
        "yarl==1.20.0" \
        "zipp==4.1.2" \
    && python3 -c "import diffusers, h5py, imagecodecs, lpips, numpy, scipy, skimage, tifffile, torch, torch_fidelity, torchmetrics, torchvision" \
    && python3 -m pip check

# The Inception v3 weights the FID uses (torch-fidelity's Inception v3, which torchmetrics loads),
# where torch looks for them, since nothing can be downloaded when a grade or the agent runs.
ARG INCEPTION_URL=https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth
ARG INCEPTION_SHA256=6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2
RUN mkdir -p /opt/torch/hub/checkpoints \
    && weights="/opt/torch/hub/checkpoints/${INCEPTION_URL##*/}" \
    && curl -fsSL -o "$weights" "$INCEPTION_URL" \
    && echo "$INCEPTION_SHA256  $weights" | sha256sum --check --strict --quiet \
    && chmod -R a+rX /opt/torch \
    && python3 -c "from torchmetrics.image.fid import NoTrainInceptionV3; NoTrainInceptionV3(name='inception-v3-compat', features_list=['2048'])"

# The training tiles: the train split of the private dataset at a pinned revision, checked file by
# file against its SHA256SUMS, whose own sha256 is pinned here. The held-out tiles are in another
# dataset, which this build never names. The dataset is private, so the build reads the hf_token
# secret arx passes to a Dockerfile that asks (HF_TOKEN on Modal).
ARG HF_REPO=Emulated-Inc/ar-terrain-generation-train
ARG HF_REVISION=9b86868718ff21ff27b4ec4e5f87ee39d340628b
ARG TRAIN_SUMS=2a0e1269e4371be11e17c4851ba3edf6d3e4e06d3b4126a8c863944ed026aea1
RUN --mount=type=secret,id=hf_token \
    token="$(cat /run/secrets/hf_token 2>/dev/null || true)"; \
    token="${token:-${HF_TOKEN:-}}"; \
    [ -n "$token" ] || { echo "the dataset is private: build with an hf_token secret" >&2; exit 1; }; \
    [ -n "$HF_REVISION" ] || { echo "HF_REVISION is not pinned yet (build/package.py upload --write)" >&2; exit 1; }; \
    [ -n "$TRAIN_SUMS" ] || { echo "TRAIN_SUMS is not pinned yet (build/package.py upload --write)" >&2; exit 1; }; \
    mkdir -p /app/data \
    && HF_HUB_OFFLINE=0 HF_TOKEN="$token" python3 -c "__import__('huggingface_hub').snapshot_download('$HF_REPO', repo_type='dataset', revision='$HF_REVISION', local_dir='/tmp/download', allow_patterns=['train/*'])" \
    && cd /tmp/download/train \
    && echo "$TRAIN_SUMS  SHA256SUMS" | sha256sum --check --strict --quiet \
    && sha256sum --check --strict --quiet SHA256SUMS \
    && mv tiles /app/data/train && mv cells.csv /app/data/cells.csv \
    && cd / && rm -rf /tmp/download \
    && test "$(ls /app/data/train | wc -l)" -eq 9851

# The Terrain Diffusion code (MIT) at a pinned commit, without any weights (it holds none). Its
# autoencoder config names four arguments its model class no longer takes, which are dropped.
ARG TERRAIN_DIFFUSION_COMMIT=e8dcb4b1a834ab2f6b1a6f5256ed7c9f2f3e8230
RUN git clone -q https://github.com/xandergos/terrain-diffusion /app/terrain-diffusion \
    && cd /app/terrain-diffusion \
    && git checkout -q "$TERRAIN_DIFFUSION_COMMIT" \
    && rm -rf .git \
    && sed -i -E '/^(emb_channels|noise_emb_dims|custom_cond_emb_dims|concat_balance)=/d' configs/autoencoder/autoencoder_x8.cfg configs/autoencoder/autoencoder_x8_squared.cfg \
    && test -f LICENSE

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
        python -c "import sys, torch; assert sys.prefix == '/opt/venv', sys.prefix" \
    && test "$(/usr/bin/python3 -c 'import sys; print(sys.prefix)')" = /usr

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

COPY data/README.md /app/data/README.md
COPY evaluator/ /app/evaluator/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given. /app/model is the agent's and is there from the start.
RUN chown -R root:root /app/data /app/evaluator /app/terrain-diffusion \
    && chmod -R a-w,a+rX /app/data /app/evaluator /app/terrain-diffusion \
    && chmod 1777 /app \
    && mkdir /app/model \
    && chown agent:agent /app/model \
    && for tool in tar setpriv flock runuser; do command -v "$tool" > /dev/null || exit 1; done

WORKDIR /app
