FROM node:20.15.1-bookworm-slim@sha256:b21bcf3e7b6e68d723eabedc6067974950941167b5d7a9e414bd5ac2011cd1c4 AS build
RUN corepack enable && corepack prepare pnpm@9.4.0 --activate
WORKDIR /build
COPY project/package.json ./
RUN pnpm install --no-frozen-lockfile
COPY project/ ./

FROM node:20.15.1-bookworm-slim@sha256:b21bcf3e7b6e68d723eabedc6067974950941167b5d7a9e414bd5ac2011cd1c4
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/lib/node_modules/corepack /usr/local/lib/node_modules/corepack
COPY --from=build /root/.cache/node/corepack /root/.cache/node/corepack
COPY --from=build /build /app/project
RUN corepack enable && cp -a /root/.cache/node/corepack /home/node/.cache-corepack && chown -R node:node /home/node/.cache-corepack /app && chmod -R a+rX /app/project && git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Builder && git config --system user.email builder@example.invalid
ENV COREPACK_HOME=/home/node/.cache-corepack LANG=C.UTF-8 HOME=/home/node
WORKDIR /app
USER node
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER node
