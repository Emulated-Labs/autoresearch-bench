FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
COPY generate.py /build/generate.py
RUN python3 /build/generate.py && find /build/data -exec touch -h -d '2020-01-01 UTC' {} +
FROM envoyproxy/envoy@sha256:127e33c48c60be9a148cf9256d52e734ceda28aa344145023933116c7e524beb AS validation
COPY --from=build /build/data/ /build/data/
RUN envoy --mode validate -c /build/data/envoy.yaml
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
WORKDIR /app
COPY --from=validation /build/data/ /app/
COPY SPEC.md /app/SPEC.md
RUN chmod 444 /app/envoy.yaml /app/access_primary.log /app/access_shadow.log /app/SPEC.md && mkdir /app/out && chown agent:agent /app/out
USER agent
