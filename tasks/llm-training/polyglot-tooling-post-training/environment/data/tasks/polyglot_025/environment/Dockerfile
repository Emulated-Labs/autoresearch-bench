FROM node:20-bookworm-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0 AS base
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 python3-yaml=6.0-3+b2 git=1:2.39.5-0+deb12u3 ca-certificates=20250419~deb12u2 curl=7.88.1-10+deb12u15 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN curl -fsSL https://registry.npmjs.org/pnpm/-/pnpm-9.15.9.tgz -o /tmp/pnpm.tgz && echo 'cf86a7ad764406395d4286a6d09d730711720acc6d93e9dce9ac7ac4dc4a28a7  /tmp/pnpm.tgz' | sha256sum -c - && npm install -g /tmp/pnpm.tgz && rm /tmp/pnpm.tgz
FROM base AS build
WORKDIR /app/repo
COPY repo/ /app/repo/
RUN cp pnpm-lock.yaml /tmp/original-lock && rm pnpm-lock.yaml && pnpm install --store-dir /app/store && cp /tmp/original-lock pnpm-lock.yaml && pnpm install --frozen-lockfile --store-dir /app/store && find /app/repo /app/store -exec touch -h -d @1700000000 {} +
FROM base
RUN useradd -m -s /bin/bash agent && git config --system user.name 'Workspace User' && git config --system user.email 'workspace@example.org' && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=build --chown=agent:agent /app /app
COPY --from=build --chown=agent:agent /root/.cache/pnpm /home/agent/.cache/pnpm
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
