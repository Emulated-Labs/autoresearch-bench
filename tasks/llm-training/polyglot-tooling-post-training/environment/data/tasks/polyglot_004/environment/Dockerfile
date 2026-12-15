FROM golang:1.23.6-bookworm@sha256:462f68e1109cc0415f58ba591f11e650b38e193fddc4a683a3b77d29be8bfb2c AS builder
COPY generate.py /tmp/generate.py
RUN python3 /tmp/generate.py
FROM golang:1.23.6-bookworm@sha256:462f68e1109cc0415f58ba591f11e650b38e193fddc4a683a3b77d29be8bfb2c
RUN apt-get update && apt-get install -y bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8 GOPROXY=file:///opt/proxy GOSUMDB=off GOTOOLCHAIN=local
COPY --from=builder /build/proxy /opt/proxy
COPY --from=builder /build/work /app/fleetgate
RUN useradd -m -u 1000 agent && chown -R agent:agent /app
RUN git config --system user.name Agent && git config --system user.email agent@example.com && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
