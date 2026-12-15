FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS builder
RUN python -m pip download --no-deps fastavro==1.9.7 -d /tmp/wheels && echo '919f3549e07a8a8645a2146f23905955c35264ac809f6c2ac18142bc5b9b6022  /tmp/wheels/fastavro-1.9.7-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl' | sha256sum -c - && python -m pip install --no-index --find-links=/tmp/wheels fastavro==1.9.7
COPY generate.py /tmp/generate.py
RUN python /tmp/generate.py && find /build -exec touch -h -d @1704067200 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
COPY --from=builder /tmp/wheels /tmp/wheels
RUN python -m pip install --no-index --find-links=/tmp/wheels fastavro==1.9.7 && rm -rf /tmp/wheels && useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Agent' && git config --system user.email 'agent@example.invalid'
COPY --from=builder /build/logs /app/logs
COPY --from=builder /build/practice /app/practice
COPY --from=builder /build/reader.avsc /app/reader.avsc
COPY SPEC.md /app/SPEC.md
RUN mkdir -p /app/out && chown agent:agent /app/out
WORKDIR /app
USER agent
