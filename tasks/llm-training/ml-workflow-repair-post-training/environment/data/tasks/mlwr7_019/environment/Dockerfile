FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
COPY input/ /build/result/
RUN find /build/result -exec touch -h -d "2000-01-01 UTC" {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 agent && mkdir -p /app/out && touch /app/out/fullsort.json && chown -R agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=build /build/result/ /app/
COPY METRICS.md /app/METRICS.md
RUN touch -d "2000-01-01 UTC" /app/METRICS.md
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
