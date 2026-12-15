# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     README.md                    given: the policy format, model.json and weights.bin
#     evaluator/                   given: the game, the policy network and the evaluator a grade runs,
#                                  with build/libtask.so compiled here (the grader has the same files)
#     starter/                     given: the batched environment over the evaluator's library (env.py)
#                                  and the network and its export to the format a grade reads (policy.py)
#     data/                        given
#       public.json                the public bank: the seeds of the 128 worlds a grade's public score plays
#       README.md                  the public bank's format
#     model/                       what `submit` sends, empty at the start: model.json and weights.bin
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.11 with torch for CUDA 12.8, the CUDA compiler, a C and C++ toolchain
# and OpenBLAS (the same Debian release, compiler and OpenBLAS as the grading image, so the
# evaluator here is built the same way as the grader's). The held-out bank is not in this image.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97 AS cuda-toolkit

FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Debian's own packages come at the versions of the pinned base image's release.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends gcc g++ make libc6-dev libgomp1 libopenblas-dev \
        git curl tmux ninja-build procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1" \
    && pip install --no-cache-dir "numpy==2.3.3" "pybind11==3.0.1" \
    && python3 -c "import torch, numpy, pybind11; assert torch.version.cuda.startswith('12.8')"

COPY --from=cuda-toolkit /usr/local/cuda-12.8 /usr/local/cuda-12.8
ENV CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:${PATH}

# arx's own commands (submit, clock) run in this container and need these.
RUN for tool in python3 tar setpriv flock pkill timeout nvcc; do \
        command -v "$tool" > /dev/null || { echo "missing $tool" >&2; exit 1; }; \
    done

COPY README.md /app/README.md
COPY evaluator/ /app/evaluator/
COPY starter/ /app/starter/
COPY data/ /app/data/

# `python3 -m evaluate` works from any folder, and the starter imports the evaluator's config,
# runtime and library. The evaluator sets its own BLAS settings for the games it plays.
ENV PYTHONPATH=/app/evaluator OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
RUN python3 /app/evaluator/build_native.py \
    && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod -R a-w /app \
    && chmod 1777 /app \
    && mkdir /app/model \
    && chown agent:agent /app/model \
    && cd /app/starter && python3 -c "import policy, env"

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
