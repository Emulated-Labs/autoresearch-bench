# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     README.md                    given: the policy format, model.json and weights.bin
#     evaluator/                   given: the code a grade runs: the game (native.c and pufferlib/), the
#                                  policy checks and the evaluation (runtime.py, evaluate.py)
#       build/libtask.so           the game and the native policy evaluator, built here
#     data/public/                 given: the public bank of 24 worlds, which a grade also plays
#     data/README.md               given: the public bank's format
#     nmmo3/                       the agent's own, a git repository: the batched environment over the
#                                  evaluator's library (env.py) and the policy in PyTorch with its
#                                  export (policy.py)
#     model/                       what `submit` sends and a grade reads, empty at the start:
#                                  model.json and weights.bin
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.11 with PyTorch (CUDA 12.8), the CUDA compiler, a C and C++ toolchain
# and OpenBLAS, on the same base image as the grading image, so the evaluator is built and plays the
# same way in both. The private bank is not in this image.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97 AS cuda-toolkit
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Debian's own packages come from the bookworm archive when the image is built. OpenBLAS, whose
# kernels compute the policy, has to be the version the grading image has (tests/Dockerfile), or a
# local evaluation could differ from a grade, so the build stops if Debian has moved it. util-linux
# and procps: arx's own commands need setpriv, flock, pkill and timeout.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends gcc g++ make libc6-dev libgomp1 libopenblas-dev \
        git curl tmux ninja-build procps util-linux \
    && rm -rf /var/lib/apt/lists/* \
    && test "$(dpkg-query -W -f='${Version}' libopenblas0-pthread)" = "0.3.21+ds-4"
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1" \
    && pip install --no-cache-dir "numpy==2.3.3" "pybind11==3.0.1" \
    && python3 -c "import torch, numpy, pybind11; assert torch.version.cuda.startswith('12.8')"
COPY --from=cuda-toolkit /usr/local/cuda-12.8 /usr/local/cuda-12.8
ENV CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:${PATH}

RUN for tool in python3 tar setpriv flock pkill timeout nvcc; do \
        command -v "$tool" > /dev/null || { echo "missing $tool" >&2; exit 1; }; \
    done

COPY README.md /app/README.md
COPY evaluator/ /app/evaluator/
COPY data/ /app/data/
COPY nmmo3/ /app/nmmo3/

# The evaluator's modules (runtime, config) import from any folder, as the starter does.
ENV PYTHONPATH=/app/evaluator

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
RUN python3 /app/evaluator/build_native.py \
    && cd /app/nmmo3 && python3 -c "import runtime, policy, env; runtime.library()" && cd / \
    && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && git config --system user.name "agent" \
    && git config --system user.email "agent@localhost" \
    && git config --system init.defaultBranch main \
    && chown -R agent:agent /app/nmmo3 \
    && cd /app/nmmo3 \
    && runuser -u agent -- git init -q \
    && runuser -u agent -- git add -A \
    && runuser -u agent -- git commit -qm "the starter" \
    && cd / \
    && chown -R root:root /app/README.md /app/evaluator /app/data \
    && chmod -R a-w /app/README.md /app/evaluator /app/data \
    && chown root:root /app \
    && chmod 1777 /app \
    && mkdir /app/model \
    && chown agent:agent /app/model

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
