FROM rust:1.85.1-bookworm@sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4 AS builder
WORKDIR /build
COPY project/ /build/
RUN cargo vendor --locked /vendor > /config && sed -i '/protoc-bin-vendored/d' model/Cargo.toml
FROM rust:1.85.1-bookworm@sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 developer && mkdir -p /app /opt/cargo && chown developer:developer /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Developer && git config --system user.email developer@example.org
COPY --from=builder /build /app/project
COPY --from=builder /vendor /vendor
COPY --from=builder /config /usr/local/cargo/config.toml
RUN chown -R developer:developer /app && mkdir -p /home/developer/.cargo && cp /usr/local/cargo/config.toml /home/developer/.cargo/config.toml && chown -R developer:developer /home/developer/.cargo
WORKDIR /app
USER developer
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER developer
