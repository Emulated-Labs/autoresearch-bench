# The agent's container
#
#   /app/                      the agent's working directory (it starts here)
#     data/train.csv           given: 1,000 puzzles with their answers
#     sample_adapter/          given: an adapter that meets every requirement and changes nothing
#     metric.py                given: the grader's decode settings, adapter checks and answer scoring
#                              (its docstring lists what an adapter must be)
#     infer.py                 given: the grader's decode
#     evaluate.py              given: the grader's whole routine, for puzzles of the agent's own
#     adapter/                 what `submit` sends and a grade reads, empty at the start
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: torch 2.7.1 with CUDA, and transformers, peft, trl, datasets, accelerate and
# vLLM at fixed versions, which the grading image has too. The base model is not in the image: arx
# mounts its read-only Hugging Face cache at /arx/models/hf (task.toml [[models]]) and points
# HF_HOME at it, so the model loads by its name, Qwen/Qwen3-4B-Instruct-2507.
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

# arx points HF_HOME at the read-only cache, so the datasets library gets a cache it can write.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_CACHE=/tmp/hf-datasets

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends zip curl ca-certificates procps git gcc g++ > /dev/null \
    && rm -rf /var/lib/apt/lists/*

# python3, python and pip are the image's in any shell, also one that starts without its PATH.
RUN for name in python3 python pip; do ln -sf "/opt/conda/bin/$name" "/usr/local/bin/$name"; done

# Every Python package in one step, so a later step cannot upgrade one that another depends on.
RUN pip install --no-cache-dir \
      transformers==4.55.2 peft==0.17.0 safetensors==0.5.3 accelerate==1.9.0 \
      numpy==2.2.6 datasets==4.0.0 trl==0.21.0 vllm==0.10.1.1 \
      openai==3.57.0 ray==2.60.0 sentry-sdk==2.75.0 \
    && python -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__"

# The base image's own account, if it has one, holds uid 1000, which the agent gets.
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent

COPY metric.py infer.py evaluate.py /app/
COPY data/ /app/data/
COPY sample_adapter/ /app/sample_adapter/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given. /app/adapter is the agent's, and is there from the start, empty.
RUN chmod -R a-w /app \
    && chmod 1777 /app \
    && mkdir /app/adapter \
    && chown agent:agent /app/adapter \
    && python3 /app/metric.py /app/sample_adapter

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
