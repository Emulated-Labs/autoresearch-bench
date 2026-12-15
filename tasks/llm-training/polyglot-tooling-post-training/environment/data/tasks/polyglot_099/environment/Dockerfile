FROM rust:1.82.0-bookworm@sha256:d9c3c6f1264a547d84560e06ffd79ed7a799ce0bff0980b26cf10d29af888377 AS inputs
COPY project/ /input/
RUN find /input -exec touch -h -d '2024-01-01 00:00:00 UTC' {} +
FROM rust:1.82.0-bookworm@sha256:d9c3c6f1264a547d84560e06ffd79ed7a799ce0bff0980b26cf10d29af888377
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version
RUN useradd -m -s /bin/bash agent && mkdir -p /app && chown agent:agent /app && touch /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=inputs /input/ /app/project/
RUN chmod -R a-w /app/project && mkdir -p /app/project/target && chown agent:agent /app/project/target
ENV LANG=C.UTF-8 CARGO_NET_OFFLINE=true
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
