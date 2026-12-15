FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS base
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out
FROM base AS inputs
COPY fixtures/ /inputs/
RUN find /inputs -exec touch -h -d '2025-01-01 00:00:00 UTC' {} +
FROM base
RUN git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
COPY --from=inputs /inputs/gx/ /app/gx/
COPY --from=inputs /inputs/runs.jsonl /app/runs.jsonl
COPY --from=inputs /inputs/practice/ /app/practice/
WORKDIR /app
USER agent
