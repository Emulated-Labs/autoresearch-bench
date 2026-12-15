FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY model.xml model.bin SPEC.md THIRD_PARTY_NOTICES.txt /inputs/
COPY practice/ /inputs/practice/
RUN find /inputs -exec touch -d '2020-01-01 UTC' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 openvino==2025.1.0 openvino-telemetry==2025.2.0 packaging==24.2
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
ENV LANG=C.UTF-8 HOME=/home/agent
WORKDIR /app
COPY --from=inputs /inputs/ /app/
RUN mkdir -p /app/out && chown agent:agent /app/out
USER agent
