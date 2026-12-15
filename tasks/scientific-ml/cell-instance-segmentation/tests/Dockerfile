# The grading container
#
#   /tests/                        this folder
#     test.sh, grade.py            the grade
#     metric.py                    the metric and the checks (the agent has the same file)
#     held_out/test_masks.csv      the test images' true cells, which the agent never sees
#   /app/results/                  what the agent sent, unpacked where the agent had it
#     predictions.csv              what is graded
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: metric.py, data/ (train and
#                                  test, without the test labels), and results/, which is sent
#
# The grading image, self-contained: the metric (metric.py), the held-out masks of the test images
# and the grader. A grade reads /app/results/predictions.csv and runs nothing the agent wrote, so
# it needs numpy and nothing else.
FROM python:3.11.10-slim
RUN pip install --no-cache-dir numpy==1.26.4
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY . /tests/
RUN mkdir -p /app/results /logs/verifier && chmod 755 /tests/test.sh && python3 -c "import numpy"
WORKDIR /tests
CMD ["sleep", "infinity"]
