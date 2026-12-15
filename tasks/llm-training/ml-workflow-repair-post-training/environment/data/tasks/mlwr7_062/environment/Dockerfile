FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl=7.88.1-10+deb12u15 ca-certificates=20250419~deb12u2 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://get.helm.sh/helm-v3.16.4-linux-amd64.tar.gz -o /tmp/helm.tar.gz && echo 'fc307327959aa38ed8f9f7e66d45492bb022a66c3e5da6063958254b9767d179  /tmp/helm.tar.gz' | sha256sum -c - && tar -xzf /tmp/helm.tar.gz -C /tmp
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 ca-certificates=20250419~deb12u2 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
COPY --from=build /tmp/linux-amd64/helm /usr/local/bin/helm
COPY --from=build /tmp/linux-amd64/LICENSE /usr/share/doc/helm/LICENSE
COPY chart /app/chart
COPY ci /app/ci
COPY RULES.md /app/RULES.md
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && chmod -R a-w /app/chart /app/ci /app/RULES.md && find /app/chart /app/ci /app/RULES.md -exec touch -h -t 202001010000 {} + && git config --system user.name Agent && git config --system user.email agent@example.com && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
