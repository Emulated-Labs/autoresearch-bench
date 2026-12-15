# The grading container
#
#   /tests/                         this folder
#     test.sh, grade.py             the grade
#     evaluator/                    the model, the labeling app, the evaluator and the metric (the agent has the same files)
#     initial_model/                the model's random initialization, made when this image is built:
#                                   the tensors a checkpoint must have
#     hidden_data/                  the 12 hidden images, their masks and manifest.json, which the agent never sees
#   /app/checkpoint/                what the agent sent, unpacked where the agent had it: the
#                                   weights and policy.json
#   /logs/verifier/                 where grade.py writes reward.json, report.txt and report.json
#     evaluation/                   the commands the model sent, and each image's final state and screenshot
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                           the agent's working directory: initial_model/, evaluator/,
#                                   data/, simulator/, and checkpoint/, which is what is sent
#
# The grading image: the same packages at the same versions as the agent's image, since a grade
# runs the model. It needs one GPU. The first two lines of pins are what the task's code imports
# (torch, safetensors, numpy, scipy, scikit-image, tifffile, OpenCV and Pillow) and imagecodecs,
# which the simulator names as a dependency. The next three are what those depend on, so that no
# build takes a newer release of a dependency. torch fixes the versions of its own CUDA packages.
# torchvision is for the agent's own training code, and nothing of the task imports it.
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Debian's own packages come at the versions of the pinned base image's release. Its archive drops
# a version once a newer one replaces it, so an exact pin here would stop the image from building.
RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends build-essential git procps libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      torch==2.9.1 safetensors==0.7.0 numpy==2.2.6 scipy==1.15.3 scikit-image==0.25.2 \
      tifffile==2025.6.11 imagecodecs==2025.3.30 opencv-python-headless==4.11.0.86 pillow==11.3.0 \
      MarkupSafe==3.0.4 filelock==4.2.10 fsspec==2026.9.0 imageio==2.38.1 jinja2==3.1.6 \
      lazy-loader==0.6 mpmath==1.3.0 networkx==3.6.1 packaging==26.3 sympy==1.14.0 \
      typing-extensions==4.16.0 \
    && pip install --no-cache-dir torchvision==0.24.1

COPY evaluator/ /tests/evaluator/
COPY hidden_data/ /tests/hidden_data/
COPY test.sh grade.py /tests/

ENV PYTHONPATH=/tests/evaluator
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN python3 /tests/evaluator/initial_model.py /tests/initial_model \
    && mkdir -p /logs/verifier /app/checkpoint \
    && chmod 755 /tests/test.sh \
    && chmod -R a-w /tests/evaluator /tests/hidden_data /tests/initial_model

WORKDIR /tests
CMD ["sleep", "infinity"]
