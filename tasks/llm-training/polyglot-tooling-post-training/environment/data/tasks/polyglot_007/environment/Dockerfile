FROM node:20.19.5-bookworm-slim@sha256:9e70124bd00f47dd023e349cd587132ae61892acc0e47ed641416c3e18f401c3 AS build
RUN corepack enable && corepack prepare pnpm@9.15.9 --activate
COPY workspace /work
WORKDIR /work
RUN printf 'auto-install-peers=false\n' > .npmrc && pnpm install --lockfile-only --ignore-scripts && find /work -exec touch -h -d @946684800 {} +
FROM node:20.19.5-bookworm-slim@sha256:9e70124bd00f47dd023e349cd587132ae61892acc0e47ed641416c3e18f401c3
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
COPY --from=build /work /app/workspace
COPY --from=build /root/.cache/node/corepack /root/.cache/node/corepack
RUN corepack enable && corepack prepare pnpm@9.15.9 --activate && chown -R node:node /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Relay Developer' && git config --system user.email 'relay@example.invalid'
WORKDIR /app
USER node
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER node
