FROM golang:1.22.5-bookworm@sha256:af9b40f2b1851be993763b85288f8434af87b5678af04355b1e33ff530b5765f AS build
COPY generate.py /tmp/generate.py
RUN python3 /tmp/generate.py && find /out -exec touch -h -d '2024-01-01 UTC' {} +
FROM golang:1.22.5-bookworm@sha256:af9b40f2b1851be993763b85288f8434af87b5678af04355b1e33ff530b5765f
RUN apt-get update && apt-get install -y --no-install-recommends python3=3.11.2-1+b1 bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
COPY --from=build /out/proxy /opt/goproxy
COPY --from=build --chown=agent:agent /out/app /app
ENV LANG=C.UTF-8 GOPROXY=file:///opt/goproxy GOSUMDB=off GOTOOLCHAIN=local GOFLAGS=-mod=mod
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
