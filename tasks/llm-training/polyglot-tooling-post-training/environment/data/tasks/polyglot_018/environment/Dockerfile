FROM node:20.19.5-bookworm-slim@sha256:9e70124bd00f47dd023e349cd587132ae61892acc0e47ed641416c3e18f401c3 AS build
WORKDIR /build
COPY repo/ /build/
RUN npm ci --ignore-scripts --no-audit --no-fund
FROM node:20.19.5-bookworm-slim@sha256:9e70124bd00f47dd023e349cd587132ae61892acc0e47ed641416c3e18f401c3
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir /app && chown agent:agent /app && git config --system user.name Agent && git config --system user.email agent@example.invalid && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=build --chown=agent:agent /build /app/repo
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
