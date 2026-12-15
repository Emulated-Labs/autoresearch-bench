FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY fixtures /inputs/fixtures
COPY c2_model_loading.py /inputs/c2_model_loading.py
COPY LICENSE-detectron2 /inputs/LICENSE-detectron2
RUN find /inputs -exec touch -h -d '2020-01-01 UTC' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN useradd -m -u 1000 agent && git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=inputs /inputs/ /app/
RUN mkdir -p /app/out && chown agent:agent /app/out
WORKDIR /app
USER agent
