# The grading container
#
#   /tests/                        this folder, root's alone
#     test.sh, grade.py            the grade
#     evaluator/                   the game, the policy checks and the evaluation (the agent has the same files)
#       build/libtask.so           the game and the native policy evaluator, built here
#     data/public/                 the public bank of 24 worlds (the agent has it too)
#     data/private/                the private bank of 48 worlds, which the agent never sees
#   /app/model/                    what the agent sent, unpacked where the agent had it:
#                                  model.json and weights.bin
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: README.md, evaluator/, data/public/,
#                                  nmmo3/ (the starter) and model/, which is what is sent
#
# The grading image: Python, a C compiler and OpenBLAS, on the same base image as the agent's. A
# grade reads two data files and plays them in the native evaluator. It runs nothing the agent
# wrote and needs no GPU.
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Debian's own packages come from the bookworm archive when the image is built. OpenBLAS, whose
# kernels compute the policy, has to be the version the agent's image has (environment/Dockerfile),
# or a grade could differ from the agent's own evaluation, so the build stops if Debian has moved it.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends gcc libc6-dev libgomp1 libopenblas-dev procps \
    && rm -rf /var/lib/apt/lists/* \
    && test "$(dpkg-query -W -f='${Version}' libopenblas0-pthread)" = "0.3.21+ds-4"

COPY evaluator/ /tests/evaluator/
COPY data/ /tests/data/
COPY test.sh grade.py /tests/

RUN python3 /tests/evaluator/build_native.py \
    && mkdir -p /logs/verifier /app/model \
    && chmod -R go-rwx /tests \
    && chmod 700 /tests/test.sh /logs/verifier \
    && chmod -R a-w /tests/evaluator /tests/data \
    && cd /tests && python3 -c "import grade"

WORKDIR /tests
CMD ["sleep", "infinity"]
