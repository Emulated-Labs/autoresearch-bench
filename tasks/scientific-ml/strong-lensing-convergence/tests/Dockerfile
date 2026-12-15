# The grading container
#
#   /tests/              this folder
#     test.sh, grade.py  the grade
#     metric.py          validation and annulus R^2 metric (shared with agent image)
#     simulator.py       forward simulator constants and NFW convergence renderer (shared)
#     data/truth.npy     ground-truth annulus convergence targets (never in agent image)
#     data/parts.json    public and private split labels for each lens
#   /app/results/        the agent artifact folder holding kappa.npy
#   /logs/verifier/      where grade.py writes reward.json, report.txt and report.json
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install --no-cache-dir "numpy==2.5.5"

COPY test.sh grade.py metric.py simulator.py prepare.py /tests/
RUN cd /tests && python3 prepare.py judge --out /tests/data && rm -f /tests/prepare.py

RUN chmod 755 /tests/test.sh \
    && chmod -R a-w /tests \
    && chmod -R go-rwx /tests/data \
    && mkdir -p /logs/verifier /app/results \
    && cd /tests && python3 -c "import grade, metric"

WORKDIR /tests
CMD ["sleep", "infinity"]
