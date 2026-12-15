# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     data/                        given
#       README.md                  the suites and the arrays of a suite
#       dev_1/, dev_2/             two sets of the nine suites
#         <suite>/                 config.json, train.npz, match.npz, score.npz, truth.npz
#     evaluator/                   given
#       measure.py                 runs a program on a set and scores it (the grader runs this file)
#       runner.py                  runs fit and transform under the limits, with every check
#       suites.py                  reads a suite
#       protocol.py                what predictions.npz has to hold
#       metrics.py                 the score and what is reported beside it
#     solution/                    the program, which is what `submit` sends. Empty at the start
#       fit, transform             the two programs a grade runs, once the agent writes them
#   /opt/venv/manifold-bench/      Python with NumPy, SciPy and CPU PyTorch, first on PATH
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python, the C, C++ and Node toolchains, and git, with the same base and
# packages as the grading image (keep the two in step). The runner names the interpreter by its
# path, /opt/venv/manifold-bench, which has to stay the same in both Dockerfiles and in
# evaluator/runner.py. The two sets are made when the image is built, by generator/ in a build
# stage of its own: the agent gets sets as arrays and never the files that make them. The graded
# sets are made the same way from other seeds, in the grading image.
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc g++ make git curl ca-certificates \
      nodejs npm \
      procps time util-linux findutils less \
    && rm -rf /var/lib/apt/lists/*

# torch and everything it brings come from the CPU index, each at an exact version.
RUN python -m venv /opt/venv/manifold-bench \
    && /opt/venv/manifold-bench/bin/pip install --no-cache-dir numpy==2.5.1 scipy==1.18.1 \
    && /opt/venv/manifold-bench/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
         torch==2.15.0+cpu filelock==4.2.4 fsspec==2026.9.0 Jinja2==3.1.6 MarkupSafe==3.0.3 \
         mpmath==1.3.0 networkx==3.7 setuptools==78.1.0 sympy==1.14.0 typing-extensions==4.16.0 \
    && /opt/venv/manifold-bench/bin/python -c "import numpy, scipy, torch; print(numpy.__version__, scipy.__version__, torch.__version__)"
ENV PATH=/opt/venv/manifold-bench/bin:$PATH

# The two dev sets, with clouds of network activations from four families of the coordinate bank
# (the graded sets use the other four). Each set's seed is a random integer of 128 bits, like the
# graded sets' and unrelated to them: a set's truth holds draws of its random streams, and a seed
# short enough to search for could be found from them. The sets are made read-only here, since
# changing the mode of a file in a later stage would store it in the image a second time.
FROM base AS sets
ARG DEV_1_SEED=30466646981153986244579016608463241021
ARG DEV_2_SEED=316781361327567819673740640890188027834
COPY generator/ /build/generator/
RUN python /build/generator/make_suites.py --out /sets/dev_1 --seed ${DEV_1_SEED} --neural-families 0,1,4,5 \
    && python /build/generator/make_suites.py --out /sets/dev_2 --seed ${DEV_2_SEED} --neural-families 0,1,4,5 \
    && chmod -R a+rX,a-w /sets

FROM base
COPY --from=sets /sets/ /app/data/
COPY data/README.md /app/data/README.md
COPY evaluator/ /app/evaluator/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given. The last lines check that, and read every suite of both sets through
# the evaluator.
RUN useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod -R a+rX,a-w /app/data/README.md /app/evaluator \
    && chmod 1777 /app \
    && mkdir /app/solution \
    && chown agent:agent /app/solution \
    && test "$(stat -c '%a %U' /app)" = "1777 root" \
    && test -z "$(find /app -mindepth 1 -not -path '/app/solution' -user agent)" \
    && cd /app/evaluator && PYTHONDONTWRITEBYTECODE=1 python -c "import measure, suites; from pathlib import Path; print([(folder.name, suites.load_suite(folder).true_objects) for part in ('dev_1', 'dev_2') for folder in suites.suite_folders(Path('/app/data') / part)])"

WORKDIR /app
CMD ["sleep", "infinity"]
