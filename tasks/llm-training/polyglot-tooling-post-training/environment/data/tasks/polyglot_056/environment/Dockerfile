FROM golang:1.23-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db AS build
COPY generate.py /tmp/generate.py
RUN python3 /tmp/generate.py && find /out -exec touch -h -d '2020-01-01 00:00:00 UTC' {} +

FROM golang:1.23-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 agent && mkdir -p /app && chown agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Pulse User' && git config --system user.email 'pulse@example.org'
COPY --from=build /out/corpus /app/corpus
COPY FORMAT.md /app/FORMAT.md
COPY pulse /app/pulse
RUN find /app/corpus /app/pulse /app/FORMAT.md -exec touch -h -d '2020-01-01 00:00:00 UTC' {} + && chmod -R a-w /app/corpus /app/pulse /app/FORMAT.md
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
