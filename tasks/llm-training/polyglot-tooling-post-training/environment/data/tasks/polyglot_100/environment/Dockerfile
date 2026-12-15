FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607 AS build
COPY fixture/ /input/
RUN find /input -exec touch -h -d '2000-01-01 00:00:00 UTC' {} +
FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && git config --system user.name Agent && git config --system user.email agent@example.org && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
COPY --from=build --chown=root:root /input/ /app/channel-mark/
RUN chmod -R a-w /app/channel-mark && chown agent:agent /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
