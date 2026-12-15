FROM gcc:13.5.0-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv util-linux git time \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 -s /bin/bash agent
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
COPY solver/ /app/solver/
COPY benchmark/ /app/benchmark/
RUN chown -R root:root /app && chmod 1777 /app \
    && chmod -R a-w /app/benchmark \
    && chown -R agent:agent /app/solver
WORKDIR /app
CMD ["sleep", "infinity"]
