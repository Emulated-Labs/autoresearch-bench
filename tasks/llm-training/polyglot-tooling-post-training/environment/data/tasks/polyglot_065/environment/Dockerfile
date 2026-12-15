FROM rust:1.64.0-slim-bullseye@sha256:07f3fda67888f706916d97c2ab6539a1421304f991d74d066ca59037945c938b AS legacy
FROM rust:1.85.1-slim-bookworm@sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36 AS build
COPY repo /input
RUN find /input -exec touch -h -d @1700000000 {} +
FROM rust:1.85.1-slim-bookworm@sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && git config --system user.name Agent && git config --system user.email agent@example.org && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=legacy /usr/local/rustup/toolchains/1.64.0-x86_64-unknown-linux-gnu /opt/rust-1.64
COPY --from=build --chown=root:root /input /app/repo
RUN chmod -R a-w /app/repo && chown agent:agent /app
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
