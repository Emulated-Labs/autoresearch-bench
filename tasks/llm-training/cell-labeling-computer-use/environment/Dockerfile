# The agent's container
#
#   /app/                           the agent's working directory (it starts here)
#     initial_model/                given: the model's random initialization (seed 0), and the tensors a checkpoint must have
#     evaluator/                    given: the code a grade runs: the model, the labeling app, the evaluator, the metric
#       contract.json               every fixed number: sizes, budgets, limits
#     data/                         given: 12 labeled example images: images/, masks/, manifest.json
#     simulator/                    given: the image simulator the examples and the hidden images come from
#     checkpoint/                   what `submit` sends and a grade reads, empty at the start: the
#                                   weights and policy.json, once the agent writes them
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.11 with torch (CUDA), safetensors and the imaging packages the app
# and the simulator need. The initial model is made here from seed 0, not downloaded. The hidden
# images are not in this image.
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Debian's own packages come at the versions of the pinned base image's release. Its archive drops
# a version once a newer one replaces it, so an exact pin here would stop the image from building.
RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends build-essential git procps libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The same packages at the same versions as the grading image (tests/Dockerfile). The first two
# lines are what the task's code imports (torch, safetensors, numpy, scipy, scikit-image, tifffile,
# OpenCV and Pillow) and imagecodecs, which the simulator names as a dependency. The next three are
# what those depend on, so that no build takes a newer release of a dependency. torch fixes the
# versions of its own CUDA packages. torchvision is for the agent's own training code, and nothing
# of the task imports it.
RUN pip install --no-cache-dir \
      torch==2.9.1 safetensors==0.7.0 numpy==2.2.6 scipy==1.15.3 scikit-image==0.25.2 \
      tifffile==2025.6.11 imagecodecs==2025.3.30 opencv-python-headless==4.11.0.86 pillow==11.3.0 \
      MarkupSafe==3.0.4 filelock==4.2.10 fsspec==2026.9.0 imageio==2.38.1 jinja2==3.1.6 \
      lazy-loader==0.6 mpmath==1.3.0 networkx==3.6.1 packaging==26.3 sympy==1.14.0 \
      typing-extensions==4.16.0 \
    && pip install --no-cache-dir torchvision==0.24.1

COPY evaluator/ /app/evaluator/
COPY simulator/ /app/simulator/
COPY data/ /app/data/

# `python3 -m evaluate`, `-m generate`, `-m checkpoint` and `-m metric` work from any folder.
# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
ENV PYTHONPATH=/app/evaluator
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN python3 /app/evaluator/initial_model.py /app/initial_model \
    && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod -R a-w /app \
    && chmod 1777 /app \
    && mkdir /app/checkpoint \
    && chown agent:agent /app/checkpoint

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
