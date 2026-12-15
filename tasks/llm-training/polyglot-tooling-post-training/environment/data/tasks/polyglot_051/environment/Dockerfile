FROM golang:1.23.2-bookworm@sha256:2341ddffd3eddb72e0aebab476222fbc24d4a507c4d490a51892ec861bdb71fc AS source
WORKDIR /src
COPY project/ /src/
RUN go work sync && go work vendor
RUN cp provider-aws/plugin.go /tmp/plugin.go && sed -i 's/"drift"/"legacy"/; s/"role-arn"/"access-key"/' provider-aws/plugin.go && go run -mod=vendor ./cli/cmd/strata generate generated aws && cp /tmp/plugin.go provider-aws/plugin.go && find /src -exec touch -h -d @946684800 {} +
FROM golang:1.23.2-bookworm@sha256:2341ddffd3eddb72e0aebab476222fbc24d4a507c4d490a51892ec861bdb71fc
RUN apt-get update && apt-get install -y --no-install-recommends python3=3.11.2-1+b1 bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Release Engineer' && git config --system user.email 'release@example.org'
COPY --from=source --chown=agent:agent /src/ /app/
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
