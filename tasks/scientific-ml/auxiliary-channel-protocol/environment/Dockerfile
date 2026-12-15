# The agent's container
#
#   /app/                      the agent's working directory (it starts here)
#     evaluator/               given: the grader's own measuring code
#       check_protocol.py      the static checks of a protocol.py, then one trial call of probe()
#       evaluate.py            the whole measurement of a protocol.py, on seeds the agent chooses
#       probe_runner.py        calls probe() once, in a process of its own
#       experiment.py          the teachers, the students, the controls and the transfer
#     solution/                what `submit` sends, empty at the start
#       protocol.py            what is graded, once the agent writes it
#   /opt/owlbench/bin/python   the Python to run experiments with: torch (CPU), torchvision, numpy
#   /opt/owlbench-data/        MNIST in torchvision layout (read-only)
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.11, a venv with the exact torch, torchvision and numpy a grade runs,
# MNIST, and the grader's measuring code. The seeds a grade uses are not here. The venv and MNIST
# sit under /opt because the experiment reads MNIST at /opt/owlbench-data in a grade, and a
# probe() may read it there too, so the path has to be the same in both images. The venv and
# MNIST steps are the same in tests/Dockerfile. Build on x86_64 (the torch "+cpu" wheels).
FROM python:3.11.18-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 LANG=C.UTF-8

# The system packages come from snapshot.debian.org at the date the base image was made, not from
# the live mirror, which keeps only the newest release of each package and so installs something
# else every few weeks. A snapshot never changes, so this layer installs the same versions on any
# day. check-valid-until=no: a snapshot's signed Release file is as old as the snapshot.
RUN rm -f /etc/apt/sources.list.d/debian.sources && \
    printf '%s\n' \
      'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261104T212339Z bookworm main' \
      'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261104T212339Z bookworm-updates main' \
      'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/20261104T212339Z bookworm-security main' \
      > /etc/apt/sources.list && \
    apt-get -o Acquire::Retries=5 update -qq && \
    apt-get -o Acquire::Retries=5 install -y -qq --no-install-recommends git curl ca-certificates procps zip less vim-tiny > /dev/null && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --shell /bin/bash agent

# The numerical stack a grade runs, with the versions asserted, and what torch and torchvision
# need pinned beside them. Owned by root, so the agent can use it and not change it. There is no
# network in a run, so this is the only torch on the machine.
RUN python3 -m venv /opt/owlbench && \
    /opt/owlbench/bin/pip install --quiet pip==26.0.1 && \
    /opt/owlbench/bin/pip install --quiet torch==2.8.0+cpu torchvision==0.23.0+cpu \
        filelock==4.2.4 fsspec==2026.9.0 Jinja2==3.1.6 MarkupSafe==3.0.3 mpmath==1.3.0 \
        networkx==3.6.1 pillow==13.0.0 sympy==1.14.0 typing_extensions==4.16.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    /opt/owlbench/bin/pip install --quiet numpy==2.0.2 && \
    /opt/owlbench/bin/python - <<'PY'
import numpy, torch, torchvision
assert torch.__version__ == "2.8.0+cpu", torch.__version__
assert torchvision.__version__ == "0.23.0+cpu", torchvision.__version__
assert numpy.__version__ == "2.0.2", numpy.__version__
print("toolchain ok")
PY

# MNIST in torchvision layout (download=False when it is read later).
RUN /opt/owlbench/bin/python - <<'PY'
from torchvision.datasets import MNIST
for train in (True, False):
    MNIST("/opt/owlbench-data", train=train, download=True)
print("MNIST cached")
PY

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove,
# rename or change what it was given.
COPY evaluator/ /app/evaluator/
RUN find /app -name __pycache__ -prune -exec rm -rf {} + && \
    chown -R 0:0 /app && \
    find /app -type d -exec chmod 555 {} + && \
    find /app -type f -exec chmod 444 {} + && \
    chmod 555 /app/evaluator/check_protocol.py /app/evaluator/evaluate.py && \
    chmod -R a-w /opt/owlbench /opt/owlbench-data && \
    chmod 1777 /app && \
    mkdir /app/solution && \
    chown agent:agent /app/solution && \
    test "$(stat -c '%a %U' /app)" = "1777 root" && \
    test "$(stat -c '%a %U' /app/evaluator)" = "555 root" && \
    su agent -s /bin/bash -c 'cd /app/evaluator && /opt/owlbench/bin/python -B -c "import check_protocol, probe_runner, experiment, evaluate; print(\"evaluator importable\")"'

# Harbor runs the agent through `su agent -c`, which resets PATH. This gives every
# non-interactive bash the full PATH again.
RUN printf 'export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n' > /etc/profile.d/task-path.sh
ENV BASH_ENV=/etc/profile.d/task-path.sh

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
