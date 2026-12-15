# The grading image: the simulator's Python stack (the same pins as the agent's image) and the
# grader in /tests, root's alone. Nothing the agent sends is run: grade.py reads one file,
# /app/design/layout.csv, where arx unpacks what was sent.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 mkl==2026.2.1
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY test.sh grade.py private_cases.json /tests/
COPY benchmark/ /tests/benchmark/
RUN chown -R root:root /tests && chmod -R go-rwx /tests && chmod 700 /tests/test.sh \
    && mkdir -p /app/design /logs/verifier && chmod 700 /logs/verifier \
    && python3 -c "import sys; sys.path.insert(0, '/tests/benchmark'); import pardiso; assert pardiso.MKL is not None"
WORKDIR /tests
CMD ["sleep", "infinity"]
