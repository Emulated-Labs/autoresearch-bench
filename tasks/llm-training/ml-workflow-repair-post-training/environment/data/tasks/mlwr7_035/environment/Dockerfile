FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY gt /data/gt
COPY pred /data/pred
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 nibabel==5.2.1 packaging==24.2
RUN useradd -m -s /bin/bash agent && git config --system user.name Agent && git config --system user.email agent@example.org && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
ENV LANG=C.UTF-8
COPY --from=inputs /data/gt /app/gt
COPY --from=inputs /data/pred /app/pred
RUN mkdir -p /app/out && chown agent:agent /app/out && chmod -R a-w /app/gt /app/pred && find /app/gt /app/pred -exec touch -h -d '2020-01-01 UTC' {} +
WORKDIR /app
USER agent
