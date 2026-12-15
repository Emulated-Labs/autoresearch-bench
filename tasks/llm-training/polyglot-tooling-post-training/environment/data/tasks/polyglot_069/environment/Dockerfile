FROM golang:1.23.4-bookworm@sha256:95db116434e3f21a2a15600ffc7169bf380c6bfd021b154d106fcb346721c277 AS build
COPY generate.py fetch.py /tmp/
RUN python3 /tmp/generate.py && python3 /tmp/fetch.py
RUN set -e; for d in /out/repo/*/go.mod; do (cd "$(dirname "$d")"; case "$d" in */windowsadapter/*) export GOOS=windows;; *) export GOOS=linux;; esac; GOWORK=off GOPROXY=file:///out/proxy GOSUMDB=off go list -mod=mod ./... >/dev/null); done; find /out -exec touch -h -d @1704067200 {} +
FROM golang:1.23.4-bookworm@sha256:95db116434e3f21a2a15600ffc7169bf380c6bfd021b154d106fcb346721c277
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 libevent-core-2.1-7=2.1.12-stable-8+deb12u1 libutempter0=1.2.1-3 python3-pkg-resources=66.1.1-1+deb12u2 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 agent && mkdir -p /app && chown agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Developer' && git config --system user.email 'developer@example.com'
COPY --from=build /out/repo /app/repo
COPY --from=build /out/proxy /app/proxy
COPY --from=build /out/licenses /usr/local/share/licenses
COPY LICENSE /app/repo/LICENSE
RUN find /app/repo /app/proxy -exec touch -h -d @1704067200 {} + && chmod -R a-w /app/repo /app/proxy
ENV LANG=C.UTF-8
ENV GOPROXY=file:///app/proxy GOSUMDB=off
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
