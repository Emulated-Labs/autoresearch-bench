FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS inputs
COPY fixtures/ /fixtures/
RUN find /fixtures -exec touch -h -d @1600000000 {} +
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=inputs /fixtures/ /app/bohb/
RUN chmod -R a-w /app/bohb && mkdir -p /app/out && chown agent:agent /app/out
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
