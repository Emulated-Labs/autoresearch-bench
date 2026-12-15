# The agent's container
#
#   /app/                              where the agent starts and works: root's, open the way /tmp
#                                      is, so the agent can make anything here and cannot remove or
#                                      replace what it was given
#   /app/lat/                          the agent's library, the one folder a grade is sent: a git
#     README.md                        repository that starts with only this, what we want from it
#   /app/benchmark/                    the grader's measuring code (root's, read-only)
#     run.py                           measures a library here the way a grade does
#     dev/                             dev prompts, with circuit-tracer's graphs of them
#   /app/references/circuit-tracer/    circuit-tracer's source at the pinned commit, with its history
#                                      (root's, read-only)
#   /arx/models/hf/                    Qwen3-4B and its transcoders (read-only, mounted by arx)
#
# The agent's image: the stack the grader measures with, circuit-tracer cloned with its history at
# the pinned commit into /app/references/circuit-tracer and installed from there, the library
# /app/lat (a git repository holding its README) and the benchmark /app/benchmark. The model is not
# in the image: arx mounts its cache read-only at /arx/models/hf with HF_HUB_OFFLINE=1 (task.toml
# [[models]]).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

# python3-dev: Triton compiles a small C launcher at first use and needs the headers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential curl ca-certificates procps \
        zip python3 python3-venv python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN python3 -m venv --copies /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# The same pins as tests/Dockerfile, so a library runs here on exactly the stack it is graded on.
# Every package is pinned, the ones the first of each list bring in too, and a package that is
# built from source is built with the pinned setuptools and hatchling (no build isolation), so
# the image is the same whenever it is built. torch's index has its own fsspec, which the second
# list replaces with the one datasets asks for.
RUN pip install --index-url https://download.pytorch.org/whl/cu129 \
        torch==2.13.0 cuda-bindings==12.9.7 cuda-pathfinder==1.6.0 cuda-toolkit==12.9.1 \
        filelock==4.2.4 fsspec==2026.9.0 jinja2==3.1.6 MarkupSafe==3.0.3 mpmath==1.3.0 \
        networkx==3.7 nvidia-cublas-cu12==12.9.1.4 nvidia-cuda-cupti-cu12==12.9.79 \
        nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79 \
        nvidia-cudnn-cu12==9.20.0.48 nvidia-cufft-cu12==11.4.1.4 nvidia-cufile-cu12==1.14.1.1 \
        nvidia-curand-cu12==10.3.10.19 nvidia-cusolver-cu12==11.7.5.82 \
        nvidia-cusparse-cu12==12.5.10.65 nvidia-cusparselt-cu12==0.8.1 nvidia-nccl-cu12==2.29.7 \
        nvidia-nvjitlink-cu12==12.9.86 nvidia-nvshmem-cu12==3.4.5 nvidia-nvtx-cu12==12.9.79 \
        setuptools==78.1.0 sympy==1.14.0 triton==3.7.1 typing-extensions==4.16.0 \
    && pip install --no-build-isolation \
        numpy==2.5.2 safetensors==0.8.0 tqdm==4.70.0 transformers==4.57.3 transformer-lens==3.2.1 \
        pytest==9.1.1 psutil==7.2.2 hatchling==1.33.0 accelerate==1.15.0 aiohappyeyeballs==2.7.1 \
        aiohttp==3.14.5 aiosignal==1.4.0 annotated-types==0.8.0 anyio==4.16.0 attrs==26.1.0 \
        beartype==0.23.1 better-abc==0.0.3 certifi==2026.10.23 charset_normalizer==3.5.2 \
        click==8.5.1 cwevals==0.0.1b1 datasets==5.0.1 dill==0.4.1 distro==1.9.0 einops==0.8.2 \
        fancy-einsum==0.0.3 frozenlist==1.8.0 fsspec==2026.6.0 googleapis-common-protos==1.76.0 \
        h11==0.16.0 hf-xet==1.8.0 httpcore==1.0.9 httpx==0.28.1 huggingface-hub==0.36.2 \
        idna==3.20 iniconfig==2.3.1 jaxtyping==0.3.11 markdown-it-py==4.3.0 mdurl==0.1.2 \
        multidict==7.2.1 multiprocess==0.70.19 opentelemetry-api==1.45.2 \
        opentelemetry-exporter-http-transport==0.66b2 opentelemetry-exporter-otlp-common==0.66b2 \
        opentelemetry-exporter-otlp-proto-common==1.45.2 \
        opentelemetry-exporter-otlp-proto-http==1.45.2 opentelemetry-proto==1.45.2 \
        opentelemetry-sdk==1.45.2 opentelemetry-semantic-conventions==0.66b2 packaging==26.3 \
        pandas==3.1.1 pathspec==1.1.1 platformdirs==4.14.5 pluggy==1.7.0 propcache==0.5.4 \
        protobuf==7.36.2 pyarrow==26.0.1 pydantic==2.14.3 pydantic-core==2.50.4 pygments==2.21.0 \
        python-dateutil==4.0.0 pyyaml==6.0.3 regex==2026.11.9 requests==2.34.2 rich==15.0.0 \
        sentencepiece==0.2.3 sniffio==1.3.1 tokenizers==0.22.2 tomlkit==0.15.2 \
        transformers-stream-generator==0.0.5 trove-classifiers==2026.9.21.13 typeguard==4.6.0 \
        typing-inspection==0.4.5 tzdata==2026.6 urllib3==2.8.0 wadler-lindig==0.1.8 wandb==0.31.0 \
        xxhash==4.1.0 yarl==1.25.1

RUN git config --system user.email "agent@task.local" \
    && git config --system user.name "agent" \
    && git config --system init.defaultBranch main \
    && git config --system --add safe.directory /app/references/circuit-tracer

# circuit-tracer is the baseline and the source to read: its history up to the pinned commit, and
# nothing after it. It is installed from this clone without its dependencies, since everything it
# imports is pinned above, and built with the pinned hatchling.
ARG CIRCUIT_TRACER_REPOSITORY=https://github.com/decoderesearch/circuit-tracer.git
ARG CIRCUIT_TRACER_COMMIT=80ca62b5fb68f724f085689285992a3f6d920dfc
RUN git clone --quiet --no-checkout ${CIRCUIT_TRACER_REPOSITORY} /app/references/circuit-tracer \
    && cd /app/references/circuit-tracer \
    && git checkout --quiet -B main ${CIRCUIT_TRACER_COMMIT} \
    && git remote remove origin \
    && for tag in $(git tag); do \
        git merge-base --is-ancestor "$tag" HEAD || git tag -d "$tag" > /dev/null; \
    done \
    && git reflog expire --expire=now --all && git gc --quiet --prune=now \
    && pip install --no-deps --no-build-isolation /app/references/circuit-tracer \
    && git clean -fdxq
ENV TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# CUDA bases ship an 'ubuntu' user at uid 1000. The agent user takes that uid.
RUN userdel -r ubuntu 2>/dev/null || true; useradd --create-home --uid 1000 agent
WORKDIR /app
COPY lat/ /app/lat/
COPY benchmark/ /app/benchmark/
# The library is the agent's. What it is given beside it stays root's and read-only, and /app
# itself is root's with the sticky bit, so the agent can work there and cannot remove or replace
# the benchmark or circuit-tracer's source.
RUN cd /app/lat && git init -q && git add -A \
    && GIT_AUTHOR_DATE="946684800 +0000" GIT_COMMITTER_DATE="946684800 +0000" \
        git commit -qm "What we want from lat" \
    && chown -R agent:agent /app/lat \
    && chown -R root:root /app/benchmark /app/references \
    && chmod -R a+rX,a-w /app/benchmark /app/references \
    && chown root:root /app \
    && chmod 1777 /app

# Bare `python3` and `pip` resolve to the venv even where a command runs without the image's PATH.
RUN rm -f /usr/local/bin/python3 /usr/local/bin/python /usr/local/bin/pip3 /usr/local/bin/pip \
    && printf '#!/bin/sh\nexec /opt/venv/bin/python3 "$@"\n' > /usr/local/bin/python3 \
    && printf '#!/bin/sh\nexec /opt/venv/bin/pip3 "$@"\n' > /usr/local/bin/pip3 \
    && cp /usr/local/bin/python3 /usr/local/bin/python && cp /usr/local/bin/pip3 /usr/local/bin/pip \
    && chmod 0755 /usr/local/bin/python3 /usr/local/bin/python /usr/local/bin/pip3 /usr/local/bin/pip

USER agent
CMD ["sleep", "infinity"]
