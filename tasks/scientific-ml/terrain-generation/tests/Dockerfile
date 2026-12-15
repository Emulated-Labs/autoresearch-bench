# The grading image: tests/ at /tests, run as root by test.sh.
#
#   /tests/grade.py             the grade
#   /tests/evaluator/           the measuring code, the same files the agent has in /app/evaluator
#   /tests/heldout/             readable by root alone: the public and private conditionings, the
#                               real crops' Inception statistics, the released weights' hashes
#   /opt/terrain/copybank.npy   the training tiles' detail maps the copy check matches against
#   /opt/torch/                 the Inception weights
#
# A grade runs the model folder's sample.py as `sampler` (grade.py), so nothing of the held-out
# data is readable from the process that runs submitted code.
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

# The copy check's bank, built from the training tiles (build/make_bank.py) and kept with them in a
# private dataset at a pinned revision, checked against its SHA256SUMS, whose own sha256 is pinned
# here. The dataset is private, so the build reads the hf_token secret arx passes to a Dockerfile
# that asks (HF_TOKEN on Modal).
ARG HF_REPO=Emulated-Inc/ar-terrain-generation-train
ARG HF_REVISION=9b86868718ff21ff27b4ec4e5f87ee39d340628b
ARG BANK_SUMS=4e3c61145731ff9f02c26cddcf3f6ebddae721d3c3a67f283c06f7c0432e7c8c
RUN --mount=type=secret,id=hf_token \
    token="$(cat /run/secrets/hf_token 2>/dev/null || true)"; \
    token="${token:-${HF_TOKEN:-}}"; \
    [ -n "$token" ] || { echo "the dataset is private: build with an hf_token secret" >&2; exit 1; }; \
    [ -n "$HF_REVISION" ] || { echo "HF_REVISION is not pinned yet (build/package.py upload --write)" >&2; exit 1; }; \
    [ -n "$BANK_SUMS" ] || { echo "BANK_SUMS is not pinned yet (build/package.py upload --write)" >&2; exit 1; }; \
    mkdir -p /opt/terrain \
    && HF_HUB_OFFLINE=0 HF_TOKEN="$token" python3 -c "__import__('huggingface_hub').snapshot_download('$HF_REPO', repo_type='dataset', revision='$HF_REVISION', local_dir='/tmp/download', allow_patterns=['bank/*'])" \
    && cd /tmp/download/bank \
    && echo "$BANK_SUMS  SHA256SUMS" | sha256sum --check --strict --quiet \
    && sha256sum --check --strict --quiet SHA256SUMS \
    && mv copybank.npy /opt/terrain/copybank.npy \
    && cd / && rm -rf /tmp/download \
    && chmod 0644 /opt/terrain/copybank.npy

COPY . /tests
RUN chown -R root:root /tests \
    && chmod -R a+rX,go-w /tests \
    && chmod 0700 /tests/heldout \
    && chmod 0600 /tests/heldout/* \
    && chmod 0755 /tests/test.sh \
    && chmod 0700 /root \
    && useradd --system --no-create-home --shell /usr/sbin/nologin --uid 2000 sampler
