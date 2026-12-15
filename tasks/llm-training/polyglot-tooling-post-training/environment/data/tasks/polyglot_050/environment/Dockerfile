FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS build
RUN apt-get update && apt-get install -y --no-install-recommends nodejs=18.20.4+dfsg-1~deb12u3 npm=9.2.0~ds1-1 esbuild=0.17.0-1+b2 && rm -rf /var/lib/apt/lists/*
COPY repo /src
WORKDIR /src
RUN npm install --ignore-scripts --no-audit --no-fund && find /src -exec touch -h -d '2020-01-01 00:00:00 UTC' {} +
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 nodejs=18.20.4+dfsg-1~deb12u3 npm=9.2.0~ds1-1 esbuild=0.17.0-1+b2 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=build /src /app/repo
RUN chown -R root:root /app/repo && chmod -R a-w /app/repo && mkdir -p /app && chown agent:agent /app
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
