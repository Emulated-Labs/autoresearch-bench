FROM rust:1.79.0-bookworm@sha256:9b2689d6f99ff381f178fa4361db745c8c355faecde73aa5b18b0efa84f03e62 AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3=3.11.2-1+b1
COPY create.py /tmp/create.py
RUN python3 /tmp/create.py
WORKDIR /build/ledgerline
COPY outer.lock /build/ledgerline/Cargo.lock
COPY tool.lock /build/ledgerline/tools/golden-render/Cargo.lock
RUN cargo vendor --locked --sync tools/golden-render/Cargo.toml vendor > /tmp/vendor-config && mkdir -p .cargo tools/golden-render/.cargo forks && cp /tmp/vendor-config .cargo/config.toml && cp /tmp/vendor-config tools/golden-render/.cargo/config.toml && sed -i 's|directory = "vendor"|directory = "../../vendor"|' tools/golden-render/.cargo/config.toml && cp -a vendor/comfy-table forks/comfy-table && printf '\n[patch.crates-io]\ncomfy-table = { path = "forks/comfy-table" }\n' >> Cargo.toml && cargo update --offline -p comfy-table && cargo build --offline --locked && (cd tools/golden-render && cargo build --offline --locked) && rm -rf target tools/golden-render/target && sed -i '/^\[workspace\]/,$d' tools/golden-render/Cargo.toml && sed -i 's|members = \["crates/\*"\]|members = ["crates/*", "tools/*"]|' Cargo.toml && sed -i '/^exclude = /d' Cargo.toml && find . -exec touch -h -d @946684800 {} +
FROM rust:1.79.0-bookworm@sha256:9b2689d6f99ff381f178fa4361db745c8c355faecde73aa5b18b0efa84f03e62
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && mkdir -p /app && chown agent:agent /app
RUN git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
COPY --from=build --chown=root:root /build/ledgerline /app/ledgerline
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
