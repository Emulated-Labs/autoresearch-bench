FROM node:20-bookworm-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0 AS build
COPY repo /fixture/repo
COPY store /fixture/store
COPY cache /fixture/cache

FROM node:20-bookworm-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 python3-yaml=6.0-3+b2 git=1:2.39.5-0+deb12u3 && npm install -g pnpm@9.15.4 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8 XDG_CACHE_HOME=/app/cache
COPY --from=build --chown=node:node /fixture/repo /app/repo
COPY --from=build --chown=node:node /fixture/store /app/store
COPY --from=build --chown=node:node /fixture/cache /app/cache
RUN printf '[user]\n name = Review Developer\n email = review@example.invalid\n' > /home/node/.gitconfig && cat /home/node/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && chown node:node /app
WORKDIR /app
USER node
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER node
