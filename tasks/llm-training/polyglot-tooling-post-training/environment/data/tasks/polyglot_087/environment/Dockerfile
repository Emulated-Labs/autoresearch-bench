FROM golang:1.23.1-bookworm@sha256:dba79eb312528369dea87532a65dbe9d4efb26439a0feacc9e7ac9b0f1c7f607 AS go
FROM rust:1.82-bookworm@sha256:d9c3c6f1264a547d84560e06ffd79ed7a799ce0bff0980b26cf10d29af888377 AS build
COPY project /src/project
RUN find /src/project -exec touch -h -d @1700000000 {} +
FROM rust:1.82-bookworm@sha256:d9c3c6f1264a547d84560e06ffd79ed7a799ce0bff0980b26cf10d29af888377
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 clang=1:14.0-55.7~deb12u1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
COPY --from=go /usr/local/go /usr/local/go
COPY --from=build /src/project /app/project
ENV PATH=/usr/local/go/bin:/usr/local/cargo/bin:$PATH LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && chown -R root:root /app/project && chmod -R a-w /app/project && chown agent:agent /app
RUN git config --system user.name Agent && git config --system user.email agent@example.invalid && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
