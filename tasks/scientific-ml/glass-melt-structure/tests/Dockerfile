# The grading container
#
#   /tests/                        this folder
#     test.sh, grade.py            the grade
#     metric.py                    the metric and the checks (the agent has the same file)
#     data/measured.json           which measurement files belong to each column, and each
#                                  column's part, public or private
#     data/measured/               the held-out measured curves, which the agent never sees
#   /app/results/                  what the agent sent, unpacked where the agent had it
#     predictions.csv              what is graded
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: metric.py, data/ (README.md,
#                                  materials.json, xray/, sample_predictions.csv), and results/,
#                                  which is what is sent
#
# The grading image: the metric and the held-out curves. A grade reads
# /app/results/predictions.csv and runs nothing the agent wrote, so it needs numpy and nothing else.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install --no-cache-dir "numpy==2.5.4"

COPY test.sh grade.py metric.py /tests/
COPY data/ /tests/data/
RUN chmod 755 /tests/test.sh \
    && chmod -R a-w /tests \
    && chmod -R go-rwx /tests/data \
    && mkdir -p /logs/verifier /app/results \
    && cd /tests && python3 -c "import grade"

WORKDIR /tests
CMD ["sleep", "infinity"]
