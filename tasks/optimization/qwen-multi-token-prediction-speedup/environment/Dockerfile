# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     mtpspec/                     the decoder, a git repository, edited in place: what `submit` sends
#       src/mtpspec/               the package
#       mtp_head/                  which MTP head it drafts with
#       tests/                     the package's own tests
#     benchmark/                   given: the grader's measuring code, without the graded prompts
#       measure.py                 what a grade runs: every check, each prompt's speed, memory and score
#       engine/                    runs the decoder as its own process, samples the GPU's memory,
#                                  judges every token
#       starting_decoder/          the decoder as it is at the start: the reference for every token
#       calibration.json           the window, the offered depth, the memory budget, the time limits
#       warmup_prompt.json         the prompt of the untimed warm-up, which is in no pool
#       dev_prompts.jsonl          six prompts of the same genres and length as the graded ones
#       check.py                   a quick exactness check on the dev prompts
#       bench.py                   a quick speed and memory measurement on the dev prompts
#   /arx/models/hf/                arx's read-only Hugging Face cache, with Qwen3.5-9B
#   /opt/venv/                     torch, transformers, safetensors, numpy, pytest, nvidia-ml-py
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: plain Python with no compiler, no triton and no CUDA toolkit, on purpose,
# since the decoder has to stay plain PyTorch. The model is not in the image: arx mounts its
# Hugging Face cache with Qwen/Qwen3.5-9B at the revision task.toml pins, and
# AUTORESEARCH_MODEL_PATH is that revision's folder in it.
# The base image is pinned by digest, and every Python package by version: torch and the others
# the task names, and everything they bring in, so that no build resolves a version of its own.
# triton and the CUDA toolkit's Python packages come with torch and are taken out again. The apt
# packages are not pinned by version: the Ubuntu archive lists only the current build of each
# package, so an exact version would stop the build the day the archive moves on.
FROM ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv ca-certificates git less vim-tiny procps zip curl \
    && rm -rf /var/lib/apt/lists/*

# nvidia-ml-py is how a grade samples GPU memory, so benchmark/measure.py measures it the same here.
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" VIRTUAL_ENV=/opt/venv
RUN pip install --no-cache-dir --upgrade pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    && pip install --no-cache-dir \
      MarkupSafe==3.0.4 annotated-doc==0.0.6 annotated-types==0.8.0 anyio==4.16.0 \
      certifi==2026.10.23 click==8.5.1 cuda-bindings==13.5.0 cuda-pathfinder==1.8.6 \
      cuda-toolkit==13.0.3.0 filelock==4.2.10 fsspec==2026.9.0 h11==0.16.0 hf-xet==1.8.0 \
      httpcore==1.0.9 httpx==0.28.1 huggingface-hub==1.33.0 idna==3.20 iniconfig==2.3.1 \
      jinja2==3.1.6 markdown-it-py==4.3.0 mdurl==0.1.2 mpmath==1.3.0 networkx==3.7 numpy==2.2.6 \
      nvidia-cublas==13.1.1.3 nvidia-cuda-cupti==13.0.85 nvidia-cuda-nvrtc==13.0.88 \
      nvidia-cuda-runtime==13.0.96 nvidia-cudnn-cu13==9.20.0.48 nvidia-cufft==12.0.0.61 \
      nvidia-cufile==1.15.1.6 nvidia-curand==10.4.0.35 nvidia-cusolver==12.0.4.66 \
      nvidia-cusparse==12.6.3.3 nvidia-cusparselt-cu13==0.8.1 nvidia-ml-py==13.580.65 \
      nvidia-nccl-cu13==2.29.7 nvidia-nvjitlink==13.5.37 nvidia-nvshmem-cu13==3.4.5 \
      nvidia-nvtx==13.0.85 packaging==26.3 pluggy==1.7.0 pydantic==2.14.3 pydantic-core==2.50.4 \
      pygments==2.21.0 pytest==9.1.1 pyyaml==6.0.3 regex==2026.11.9 rich==15.0.0 \
      safetensors==0.8.0 shellingham==1.5.4 sympy==1.14.0 tokenizers==0.22.2 torch==2.13.0 \
      tqdm==4.70.1 transformers==5.15.1 triton==3.7.1 typer==0.29.1 typing-extensions==4.16.0 \
      typing-inspection==0.4.5 \
    && pip uninstall -y triton cuda-toolkit cuda-bindings cuda-pathfinder \
    && python -c "import importlib.util as u; assert u.find_spec('triton') is None, 'triton must not ship'"

ENV AUTORESEARCH_MODEL_PATH=/arx/models/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
# benchmark/measure.py is told that it runs on the agent's own machine, where nothing is hidden:
# it shows the decoder's own error text, leaves out of the tree what `submit` leaves out, and
# measures with a warning on a machine a grade would refuse.
ENV MTP_LOCAL_GRADE=1

# The base image's own account holds uid 1000, which the agent gets.
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent

COPY benchmark/ /app/benchmark/
COPY --chown=agent:agent mtpspec/ /app/mtpspec/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given. /app/mtpspec starts as a git repository with one commit, and with the
# same file times in every build of this image.
RUN git config --system user.email "agent@localhost" \
    && git config --system user.name "agent" \
    && git config --system init.defaultBranch main \
    && chmod -R a+rX /app/benchmark \
    && chmod -R a-w /app/benchmark \
    && chmod 1777 /app \
    && cd /app/mtpspec \
    && runuser -u agent -- git init -q \
    && runuser -u agent -- git add -A \
    && runuser -u agent -- git commit -qm "The starting decoder" \
    && find /app/mtpspec -exec touch -h -t 202601010000.00 {} + \
    && diff -r /app/mtpspec/src/mtpspec /app/benchmark/starting_decoder/src/mtpspec \
    && runuser -u agent -- python3 /app/benchmark/measure.py --src /app/mtpspec --build-only

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
