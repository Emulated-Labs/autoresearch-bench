# The grading container
#
#   /tests/                        this folder, readable by root alone
#     test.sh, grade.py            the grade
#     evaluator/                   measure.py, runner.py, suites.py, protocol.py and metrics.py (the
#                                  agent has the same five)
#     data/public/, data/private/  the graded sets, made when this image is built
#       <suite>/                   nine in each set
#         config.json, train.npz   what fit is handed
#         match.npz, score.npz     the rows transform is handed
#         truth.npz                what the outputs are scored against
#   /app/solution/                 what the agent sent, unpacked where the agent had it
#     fit, transform               the two programs a grade runs
#   /opt/venv/manifold-bench/      Python with NumPy, SciPy and CPU PyTorch, as in the agent's image
#   /var/lib/measure/              where a grade stages the program's run folders
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: evaluator/, data/dev_1
#                                  and data/dev_2 (sets from other seeds), and solution/, which is
#                                  what is sent
#
# The grading image: the same base, toolchains and packages as the agent's image (keep the two in
# step), because a grade builds and runs the program from source. The runner names the interpreter
# by its path, /opt/venv/manifold-bench, which has to stay the same in both Dockerfiles and in
# evaluator/runner.py. The two graded sets are made by generator/ in a build stage of its own, which
# is not in the finished image, and their seeds are long, random and only in this file, so a
# program cannot make a set's truth again. A grade runs the program's commands as the account
# `measured`.
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc g++ make ca-certificates \
      nodejs npm \
      procps time util-linux findutils \
    && rm -rf /var/lib/apt/lists/*

# torch and everything it brings come from the CPU index, each at an exact version.
RUN python -m venv /opt/venv/manifold-bench \
    && /opt/venv/manifold-bench/bin/pip install --no-cache-dir numpy==2.5.1 scipy==1.18.1 \
    && /opt/venv/manifold-bench/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
         torch==2.15.0+cpu filelock==4.2.4 fsspec==2026.9.0 Jinja2==3.1.6 MarkupSafe==3.0.3 \
         mpmath==1.3.0 networkx==3.7 setuptools==78.1.0 sympy==1.14.0 typing-extensions==4.16.0 \
    && /opt/venv/manifold-bench/bin/python -c "import numpy, scipy, torch; print(numpy.__version__, scipy.__version__, torch.__version__)"
ENV PATH=/opt/venv/manifold-bench/bin:$PATH

# The graded sets: new draws of the nine suites, with clouds of network activations from four
# families of the coordinate bank that the dev sets do not use. Each set's seed is a random integer
# of 128 bits that is in this file alone: a set's files hold draws of its random streams, and a
# seed short enough to search for could be found from them. The sets are closed to everyone but
# root here, since changing the mode of a file in a later stage would store it in the image a
# second time.
FROM base AS sets
ARG PUBLIC_SEED=328270823560532748273702014463950566079
ARG PRIVATE_SEED=238108286744819108549026902714066059818
COPY generator/ /build/generator/
RUN python /build/generator/make_suites.py --out /sets/public --seed ${PUBLIC_SEED} --neural-families 2,3,6,7 \
    && python /build/generator/make_suites.py --out /sets/private --seed ${PRIVATE_SEED} --neural-families 2,3,6,7 \
    && chmod -R go-rwx /sets

FROM base
COPY --from=sets /sets/ /tests/data/
COPY test.sh grade.py /tests/
COPY evaluator/ /tests/evaluator/

# The program's commands run as `measured`. /tests is closed to it whole: it is handed a suite's
# rows in a run folder of its own and reads nothing else of a set.
RUN useradd --no-create-home --shell /usr/sbin/nologin --uid 1500 measured \
    && chmod 755 /tests/test.sh \
    && chmod -R go-rwx /tests \
    && mkdir -p /logs/verifier /app/solution /var/lib/measure \
    && chmod 700 /logs/verifier \
    && chmod 711 /var/lib/measure \
    && cd /tests && python -c "import grade, suites; print([len(suites.suite_folders(grade.HERE / 'data' / part)) for part in grade.PARTS])"

WORKDIR /tests
CMD ["sleep", "infinity"]
