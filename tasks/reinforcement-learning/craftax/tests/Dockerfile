# The grading container
#
#   /tests/                        this folder
#     test.sh, grade.py            the grade
#     evaluator/                   the game, the policy network and the evaluator (the agent has the
#                                  same files), with build/libtask.so compiled here
#     data/public.json             the public bank (the agent has the same file)
#     data/private.json            the held-out bank, which the agent never sees, readable by root alone
#   /app/model/                    what the agent sent, unpacked where the agent had it:
#                                  model.json and weights.bin
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: README.md, evaluator/, starter/,
#                                  data/public.json, and model/, which is what is sent
#
# The grading image: Python's standard library, a C compiler and OpenBLAS, the same as the agent's
# image has, to build the same library from the same sources. A grade reads model.json and
# weights.bin as data and runs nothing the agent wrote.
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Debian's own packages come at the versions of the pinned base image's release.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends gcc libc6-dev libgomp1 libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

COPY test.sh grade.py /tests/
COPY evaluator/ /tests/evaluator/
COPY data/ /tests/data/
RUN python3 /tests/evaluator/build_native.py \
    && chmod 755 /tests/test.sh \
    && chmod 400 /tests/data/private.json \
    && chmod -R a-w /tests \
    && mkdir -p /logs/verifier /app/model \
    && cd /tests && python3 -c "import grade"

WORKDIR /tests
CMD ["sleep", "infinity"]
