FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS inputs
COPY requests.jsonl redis_monitor.log deploy_events.json /input/
COPY app/cache.py /input/app/cache.py
RUN find /input -exec touch -h -d @1700000000 {} +

FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 redis-server=5:7.0.15-1~deb12u10 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=inputs /input/ /app/
WORKDIR /app
USER agent
