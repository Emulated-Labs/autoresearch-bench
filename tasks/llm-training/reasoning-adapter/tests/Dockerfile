# The grading container
#
#   /tests/                    this folder
#     test.sh, grade.py        the grade
#     metric.py                the decode settings, adapter checks and answer scoring
#     infer.py                 the decode
#     evaluate.py              the routine grade.py runs on the hidden puzzles
#                              (the agent has the same three files)
#     data/test.csv            the 480 hidden puzzles, their answers and which part each is in,
#                              which the agent never sees
#   /app/adapter/              what the agent sent, unpacked where the agent had it: the adapter
#                              that is graded
#   /logs/verifier/            where grade.py writes reward.json, report.txt, report.json and
#                              evaluate.log
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                      the agent's working directory: data/train.csv, sample_adapter/,
#                              metric.py, infer.py, evaluate.py, and adapter/, which is what is
#                              sent
#
# The grading image: the same torch, transformers, peft and vLLM as the agent's image, so a grade
# decodes with the code the agent can run. The base model is not in the image: arx mounts the same
# read-only Hugging Face cache at /arx/models/hf, and infer.py finds the model there by its name
# and revision.
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends zip curl ca-certificates procps git gcc g++ > /dev/null \
    && rm -rf /var/lib/apt/lists/*

# python3, python and pip are the image's in any shell. arx grades in a Modal function, whose
# container runs `python`.
RUN for name in python3 python pip; do ln -sf "/opt/conda/bin/$name" "/usr/local/bin/$name"; done

# Every Python package in one step, so a later step cannot upgrade one that another depends on.
RUN pip install --no-cache-dir \
      transformers==4.55.2 peft==0.17.0 safetensors==0.5.3 accelerate==1.9.0 \
      numpy==2.2.6 datasets==4.0.0 trl==0.21.0 vllm==0.10.1.1 \
      openai==3.57.0 ray==2.60.0 sentry-sdk==2.75.0 \
    && python -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__"

COPY test.sh grade.py metric.py infer.py evaluate.py /tests/
COPY data/ /tests/data/
RUN chmod 755 /tests/test.sh \
    && chmod -R a-w /tests \
    && test -s /tests/data/test.csv \
    && mkdir -p /app/adapter /logs/verifier \
    && python3 -c "import torch, transformers, peft, safetensors, vllm"

WORKDIR /tests
ENTRYPOINT []
CMD ["sleep", "infinity"]
