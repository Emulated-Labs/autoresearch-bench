FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607 AS build
WORKDIR /src
COPY project/go.mod project/state.go project/release.sh project/release.lock ./
RUN go mod download github.com/google/uuid@v1.6.0 && go mod tidy && go mod vendor && \
    mkdir -p /tool && cd /tool && go mod init example.org/tools && go get golang.org/x/tools/cmd/stringer@v0.26.0 && go mod download all && \
    mkdir -p /proxy && cp -a /go/pkg/mod/cache/download/. /proxy/ && find /src /proxy -exec touch -h -d '2000-01-01 00:00:00 UTC' {} +
FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version && \
    useradd -m -u 1000 agent && mkdir -p /app && chown agent:agent /app && \
    git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && \
    git config --system user.name Agent && git config --system user.email agent@example.org
COPY --from=build /src /app/anchor-db
COPY --from=build /proxy /opt/proxy
RUN chmod -R a-w /app/anchor-db /opt/proxy
ENV LANG=C.UTF-8 GOPROXY=file:///opt/proxy GOSUMDB=off GOTOOLCHAIN=local
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
