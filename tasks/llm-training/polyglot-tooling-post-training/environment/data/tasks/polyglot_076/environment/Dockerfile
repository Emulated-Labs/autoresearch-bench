FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607 AS build
COPY project /src/project
RUN find /src/project -exec touch -h -d '2024-01-01 00:00:00 UTC' {} +
FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app && chown agent:agent /app && git config --system user.name Agent && git config --system user.email agent@example.com && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && touch /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && chown agent:agent /home/agent/.gitconfig
COPY --from=build --chown=agent:agent /src/project /app/project
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
