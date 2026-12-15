FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
ADD --checksum=sha256:f1a969745bf95a0e894d7f2bde023b919ad9fbc688c6e2c7412ee54b0770cae9 https://files.pythonhosted.org/packages/source/e/eco2ai/eco2ai-0.3.10.tar.gz /tmp/eco.tar.gz
RUN mkdir /source && tar -xzf /tmp/eco.tar.gz -C /source --strip-components=1 && find /source -type d -name __pycache__ -prune -exec rm -rf {} + && find /source -name .DS_Store -delete
COPY fixtures/ /fixtures/
RUN find /fixtures /source -exec touch -h -d '2025-01-01 00:00:00 UTC' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && mkdir -p /app/out && chown agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org && touch /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig
COPY --from=inputs /fixtures/ /app/
COPY --from=inputs /source/ /opt/eco2ai/
WORKDIR /app
USER agent
