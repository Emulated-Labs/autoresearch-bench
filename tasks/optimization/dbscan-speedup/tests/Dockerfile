# The grading container
#
#   /tests/                    this folder (root only, but for benchmark/)
#     test.sh, grade.py        the grade
#     benchmark/               the measuring code (the agent has the same files in /app/benchmark)
#     test_parity.py           the parity tests
#     reference_dbscan.cpp     the exact DBSCAN the reference labels come from, compiled at build
#     held_out/                the seeds of the graded clouds and the hand-built parity sets
#     graded/                  the reference labels of every graded cloud, made at build: the
#                              cloud of each first call and of every timed call
#   /app/dbscan-torch/         the submission, unpacked where the agent had it
#   /opt/venv/                 the grader's own packages
#   /opt/solver/               a clean venv (torch and numpy) the library is installed into
#   /work/                     where the grader makes the folders of the library's processes
#                              (root only can write it: each process gets a folder of its own inside)
#   /logs/verifier/            where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/dbscan-torch/, /app/benchmark/, /opt/venv/
#
# The grading image, a self-contained grader for a dbscan-torch library. The grader runs in /opt/venv.
# The library is installed into a clean venv, /opt/solver (torch and numpy only), and built and run
# there as `nobody`. The exact reference DBSCAN is compiled and the reference labels of every graded
# cloud and parity set are made here, at build. Everything under /tests but benchmark/ is readable
# by root only, so the library never sees a seed or a reference label. The grader opens the GPU's
# device files to `nobody` only for the install and the CUDA measurements (benchmark/sandbox.py).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM ${BASE_IMAGE}
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv python3-pip build-essential ninja-build util-linux \
      ca-certificates procps \
    && rm -rf /var/lib/apt/lists/*

# Every Python package is pinned, the ones torch and pytest bring with them included (torch pins
# its own CUDA libraries and triton exactly). The apt packages are the base image's Ubuntu 24.04.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    && /opt/venv/bin/pip install --no-cache-dir --index-url ${TORCH_INDEX} torch==2.8.0 \
         filelock==4.2.4 fsspec==2026.9.0 jinja2==3.1.6 markupsafe==3.0.3 mpmath==1.3.0 \
         networkx==3.7 sympy==1.14.0 typing-extensions==4.16.0 \
    && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6 psutil==6.1.1 pytest==9.1.1 \
         iniconfig==2.3.1 packaging==26.3 pluggy==1.7.0 pygments==2.21.0
RUN python3 -m venv /opt/solver \
    && /opt/solver/bin/pip install --no-cache-dir --upgrade pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    && /opt/solver/bin/pip install --no-cache-dir --index-url ${TORCH_INDEX} torch==2.8.0 \
         filelock==4.2.4 fsspec==2026.9.0 jinja2==3.1.6 markupsafe==3.0.3 mpmath==1.3.0 \
         networkx==3.7 sympy==1.14.0 typing-extensions==4.16.0 \
    && /opt/solver/bin/pip install --no-cache-dir numpy==2.2.6

# Packages a reference library behind the dbscan_torch interface needs, installed into the solver
# venv only when we build an image to grade reference libraries. The value is passed to pip install
# as it is (an --extra-index-url may go in it). Empty by default, so a normal grading image is
# unchanged.
ARG REFERENCE_PACKAGES=""
RUN if [ -n "${REFERENCE_PACKAGES}" ]; then \
      /opt/solver/bin/pip install --no-cache-dir ${REFERENCE_PACKAGES}; \
    fi

# python3 and python are the grader's venv in any shell (a wrapper, not a symlink: a symlink to a
# venv's python resolves past pyvenv.cfg).
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python3 "$@"\n' > /usr/local/bin/python3 \
    && chmod 755 /usr/local/bin/python3 && ln -sf /usr/local/bin/python3 /usr/local/bin/python

COPY . /tests/
# The reference labels (/tests/graded, about 1.6 GB) are made and given their final modes in one
# step, so a later chmod does not rewrite them into a second image layer. go-rwx leaves everything
# under /tests to root, 711 lets any account reach /tests itself, and a+rX opens benchmark/ (the
# measuring code the agent also gets). graded/ and held_out/ stay root-only.
RUN g++ -O2 -std=c++17 -ffp-contract=off -o /tests/reference_dbscan /tests/reference_dbscan.cpp \
    && /opt/venv/bin/python3 /tests/make_graded_clouds.py --reference /tests/reference_dbscan --out /tests/graded \
    && test -f /tests/graded/manifest.json \
    && chmod -R go-rwx /tests && chmod 711 /tests && chmod -R a+rX /tests/benchmark

RUN mkdir -p /app /logs/verifier /work /opt/build \
    && chmod 755 /app /work \
    && chown -R nobody:nogroup /opt/solver /opt/build \
    && /opt/venv/bin/python3 -c "import torch, numpy, psutil, pytest" \
    && /opt/solver/bin/python3 -c "import torch, numpy"

ENV PATH=/opt/venv/bin:${PATH} SOLVER_PYTHON=/opt/solver/bin/python3
WORKDIR /tests
CMD ["sleep", "infinity"]
