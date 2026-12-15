FROM golang:1.23.2-bookworm@sha256:2341ddffd3eddb72e0aebab476222fbc24d4a507c4d490a51892ec861bdb71fc AS build
COPY generate.py /tmp/generate.py
RUN python3 /tmp/generate.py
FROM golang:1.23.2-bookworm@sha256:2341ddffd3eddb72e0aebab476222fbc24d4a507c4d490a51892ec861bdb71fc
RUN apt-get update && apt-get install -y --no-install-recommends python3=3.11.2-1+b1 bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
ENV LANG=C.UTF-8 GOTOOLCHAIN=auto GOPROXY=off
COPY --from=build --chown=agent:agent /out/repo /app/repo
WORKDIR /app
RUN chown agent:agent /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
