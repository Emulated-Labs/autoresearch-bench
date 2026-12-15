# The grading container
#
#   /tests/                        this folder
#     test.sh, grade.py            the grade
#     metric.py                    the metric and the checks (the agent has the same file)
#     data/test/signals.csv.gz     the test records' true signals, which the agent never sees
#     data/test/records.csv        each test record's sampling rate, part (public or private) and
#                                  image condition
#   /app/results/                  what the agent sent, unpacked where the agent had it
#     predictions.csv              what is graded
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: metric.py, data/ (train
#                                  and test, without the test signals), and results/, which is sent
#
# The grading image: the metric and the test records' true signals. A grade reads
# /app/results/predictions.csv and runs nothing the agent wrote, so it needs numpy, pandas and
# scipy and nothing else.
FROM python:3.11.10-slim
RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.3 scipy==1.13.1
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY test.sh grade.py metric.py /tests/
COPY data/ /tests/data/
RUN chmod 755 /tests/test.sh \
    && mkdir -p /logs/verifier /app/results \
    && cd /tests && python3 -c "import grade"
WORKDIR /tests
CMD ["sleep", "infinity"]
