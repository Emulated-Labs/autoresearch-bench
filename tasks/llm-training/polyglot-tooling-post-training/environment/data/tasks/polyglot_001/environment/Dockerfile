FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS builder
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://github.com/sqlc-dev/sqlc/releases/download/v1.27.0/sqlc_1.27.0_linux_amd64.tar.gz -o /tmp/sqlc.tar.gz && echo 'f56954667ca54dce79a9246aa8b01b734f5deb6d2064f630f98cebe4fb4b8933  /tmp/sqlc.tar.gz' | sha256sum -c - && tar -xzf /tmp/sqlc.tar.gz -C /tmp sqlc
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
COPY --from=builder /tmp/sqlc /usr/local/bin/sqlc
COPY repo /app/repo
COPY system.conf /etc/gitconfig
RUN useradd -m -u 1000 agent && chown agent:agent /app && chmod -R a-w /app/repo && find /app/repo -exec touch -h -d '2020-01-01 UTC' {} +
RUN git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
