# The grading container
#
#   /tests/                    this folder, which root alone can read
#     test.sh, grade.py        the grade
#     evaluator/               the measuring code (the agent has the same files)
#       check_protocol.py      the static checks of a protocol.py
#       probe_runner.py        calls probe() once, in a process of its own
#       experiment.py          the teachers, the students, the controls and the transfer
#       evaluate.py            the whole measurement on seeds of one's own (a grade does not run it)
#     held_out/seeds.json      the seed probe() is given, and the public and the private seed
#   /opt/owlbench/bin/python   the Python everything runs with: torch (CPU), torchvision, numpy
#   /opt/owlbench-data/        MNIST, where the experiment reads it and a probe() may too
#   /app/solution/             what the agent sent, unpacked where the agent had it
#     protocol.py              what is graded
#   /logs/verifier/            where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                      the agent's working directory: evaluator/, and
#                              solution/ (protocol.py), which is what is sent
#   /opt/owlbench, /opt/owlbench-data    the same Python and MNIST
#
# The grading image: the same Python, torch and MNIST as the agent's image, and the account
# probe() runs as. It installs nothing from the system's package archive. Build on x86_64.
FROM python:3.11.18-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 LANG=C.UTF-8

# The numerical stack the experiment runs with, the versions asserted, and what torch and
# torchvision need pinned beside them.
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

# MNIST at the fixed path evaluator/experiment.py reads (download=False when it is read later).
RUN /opt/owlbench/bin/python - <<'PY'
from torchvision.datasets import MNIST
for train in (True, False):
    MNIST("/opt/owlbench-data", train=train, download=True)
print("MNIST cached")
PY

# A protocol's probe() runs as this account, which nothing else uses.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin owlbench-probe

# /tests is root's alone, so the account probe() runs as can read neither the seeds nor any other
# file of the grader. The last three lines check that, after a check that the evaluator imports.
COPY test.sh grade.py /tests/
COPY evaluator/ /tests/evaluator/
COPY held_out/ /tests/held_out/
RUN chown -R 0:0 /tests && chmod -R go-rwx /tests && chmod 700 /tests/test.sh && \
    mkdir -p /logs/verifier /app/solution && \
    cd /tests/evaluator && \
    /opt/owlbench/bin/python -B -c "import check_protocol, probe_runner, experiment, evaluate; print('evaluator importable')" && \
    find /tests -name __pycache__ -prune -exec rm -rf {} + && \
    runuser -u owlbench-probe -- true && \
    ! runuser -u owlbench-probe -- ls /tests > /dev/null 2>&1 && \
    ! runuser -u owlbench-probe -- cat /tests/held_out/seeds.json > /dev/null 2>&1

WORKDIR /tests
CMD ["sleep", "infinity"]
