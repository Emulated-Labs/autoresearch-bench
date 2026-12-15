# The agent's image: the simulator's Python stack (NumPy, SciPy and Intel MKL, whose PARDISO is the
# sparse solver, the same pins as the grading image), autograd, the grader's own code in
# /app/benchmark and the starting design in /app/design, which is what is sent.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
RUN apt-get update && apt-get install -y --no-install-recommends git procps util-linux \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 mkl==2026.2.1 autograd==1.9.1 \
    && useradd -m -u 1000 -s /bin/bash agent
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY benchmark/ /app/benchmark/
COPY design/ /app/design/
RUN chown -R root:root /app && chmod 1777 /app \
    && chmod -R a-w /app/benchmark \
    && chown -R agent:agent /app/design \
    && python3 -c "import sys; sys.path.insert(0, '/app/benchmark'); import pardiso; assert pardiso.MKL is not None"
WORKDIR /app
CMD ["sleep", "infinity"]
