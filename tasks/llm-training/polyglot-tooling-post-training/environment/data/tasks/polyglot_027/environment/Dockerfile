FROM node:20.15.1-bookworm@sha256:6326b52a508f0d99ffdbfaa29a69380321b215153db6f32974835bac71b38fa4 AS build
WORKDIR /build
COPY repo/package.json repo/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY repo/codegen.yml ./
COPY repo/packages ./packages
RUN find /build -exec touch -h -d '2020-01-01 UTC' {} +
FROM node:20.15.1-bookworm@sha256:6326b52a508f0d99ffdbfaa29a69380321b215153db6f32974835bac71b38fa4
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version
COPY --from=build /build /app/repo
RUN chown -R node:node /app && mkdir -p /home/node && chown node:node /home/node
RUN git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Quayside && git config --system user.email dev@example.org
WORKDIR /app
USER node
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER node
