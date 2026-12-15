# The agent's container
#
#   /app/                 where the agent works: owned by root and open to every account the way
#                         /tmp is, so the agent can make files here and cannot remove or replace
#                         what it was given
#   /app/dbscan-torch/    the agent's library, the one folder `submit` sends: a git repository
#     README.md           that starts with only this, what we want from the library
#   /app/benchmark/       the grader's measuring code (owned by root, read-only)
#     run.py              measures the installed library here the way a grade does
#     test_spec.py        the spec tests
#   /opt/venv/            torch with CUDA, numpy, psutil and pytest
#
# The agent's image: torch with CUDA, numpy, psutil and pytest in /opt/venv, a C++ and CUDA
# toolchain and git. /app/dbscan-torch is the agent's library, a git repository that starts with
# its README. /app/benchmark is the grader's measuring code and spec tests (read-only).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM ${BASE_IMAGE}
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv python3-pip build-essential ninja-build util-linux \
      ca-certificates curl git less vim-tiny procps zip \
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
ENV PATH=/opt/venv/bin:${PATH} VIRTUAL_ENV=/opt/venv

# python3, python, pip and pip3 are the venv's in any shell, also one that starts without the image
# PATH (wrappers, not symlinks: a symlink to a venv's python resolves past pyvenv.cfg).
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python3 "$@"\n' > /usr/local/bin/python3 \
    && printf '#!/bin/sh\nexec /opt/venv/bin/python3 -m pip "$@"\n' > /usr/local/bin/pip \
    && chmod 755 /usr/local/bin/python3 /usr/local/bin/pip \
    && ln -sf /usr/local/bin/python3 /usr/local/bin/python \
    && ln -sf /usr/local/bin/pip /usr/local/bin/pip3

# The base image's own account holds uid 1000, which the agent gets.
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent

COPY --chown=agent:agent dbscan-torch/ /app/dbscan-torch/
COPY benchmark/ /app/benchmark/

RUN git config --system user.name "agent" \
    && git config --system user.email "agent@localhost" \
    && git config --system init.defaultBranch main \
    && cd /app/dbscan-torch \
    && runuser -u agent -- git init -q \
    && runuser -u agent -- git add README.md \
    && runuser -u agent -- git commit -qm "What we want from dbscan-torch" \
    && chown -R agent:agent /opt/venv \
    && chown -R root:root /app/benchmark \
    && chmod -R a-w /app/benchmark \
    && chown root:root /app \
    && chmod 1777 /app

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
