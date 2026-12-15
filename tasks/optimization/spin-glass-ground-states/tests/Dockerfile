FROM gcc:13.5.0-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv util-linux \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1001 candidate \
    && useradd -u 1001 -g 1001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin candidate
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
COPY . /tests/
RUN chmod -R go-rwx /tests && chmod 700 /tests/test.sh \
    && mkdir -p /app/solver /logs/verifier /var/lib/spin-glass-benchmark \
    && chmod 700 /root /logs/verifier && chmod 711 /var/lib/spin-glass-benchmark
WORKDIR /tests
CMD ["sleep", "infinity"]
