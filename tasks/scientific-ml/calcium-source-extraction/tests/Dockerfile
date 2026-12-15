# The grading container
#
#   /tests/                        this folder
#     test.sh, grade.py            the grade
#     metric.py                    the metric and the checks (the agent has the same file)
#     data/test/ground_truth/      the graded movie's true cells, which the agent never sees
#   /app/results/                  what the agent sent, unpacked where the agent had it
#     predictions.npz              what is graded
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: metric.py, data/train/
#                                  (with ground_truth/), data/test/, and results/, which is what is sent
#
# The grading image: the metric and the graded movie's true cells. A grade reads
# /app/results/predictions.npz and runs nothing the agent wrote, so it needs numpy and scipy and
# nothing else.
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir "numpy==1.26.4" "scipy==1.13.1"

COPY test.sh grade.py metric.py /tests/
COPY data/ /tests/data/
RUN chmod 755 /tests/test.sh \
    && chmod -R a-w /tests \
    && mkdir -p /logs/verifier /app/results \
    && cd /tests && python3 -c "import grade"

WORKDIR /tests
CMD ["sleep", "infinity"]
