FROM golang:1.22.8-bookworm@sha256:3f0457a0a56a926d93c2baf4cf0057a645e8ff69ff31314080fcc62389643b8e AS build
WORKDIR /src
COPY go.mod deps.go ./
RUN go mod tidy && go mod vendor
FROM golang:1.22.8-bookworm@sha256:3f0457a0a56a926d93c2baf4cf0057a645e8ff69ff31314080fcc62389643b8e
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version
ENV LANG=C.UTF-8 GOTOOLCHAIN=local GOFLAGS=-mod=vendor
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system user.name Agent && git config --system user.email agent@example.com && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
COPY --from=build /src/go.mod /src/go.sum ./
COPY --from=build /src/vendor ./vendor
COPY cases.json ./
RUN chown -R agent:agent /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
