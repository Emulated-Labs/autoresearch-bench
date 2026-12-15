FROM golang:1.23.12-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db AS build
ENV GOTOOLCHAIN=local
RUN go mod download -json golang.org/x/net@v0.33.0 >/tmp/download.json
COPY relay /src/relay
RUN find /src/relay -exec touch -h -d @1704067200 {} +
FROM golang:1.23.12-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 python3=3.11.2-1+b1 tmux=3.3a-3 asciinema=2.2.0-1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8 GOTOOLCHAIN=local GOPROXY=off GOSUMDB=off GOPATH=/opt/gopath
COPY --from=build /go/pkg/mod /opt/gopath/pkg/mod
COPY --from=build /src/relay /app/relay
RUN useradd -m -u 1000 agent && chown -R agent:agent /app && printf '[user]\n name = Agent\n email = agent@example.test\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
