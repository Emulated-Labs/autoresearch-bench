FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY fixtures/ /inputs/
RUN find /inputs -exec touch -h -d @1609459200 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN pip install --no-cache-dir numpy==1.26.4
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && touch /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=inputs /inputs/ /app/
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
