FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl=7.88.1-10+deb12u15 ca-certificates=20250419~deb12u2 xz-utils=5.4.1-1+deb12u2 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://static.rust-lang.org/dist/rust-1.82.0-x86_64-unknown-linux-gnu.tar.xz -o /tmp/rust.tar.xz && echo '8a6bf24ca1fee2bd861590431c7954674191a0c0dfa0af4169731bc1459cf58a  /tmp/rust.tar.xz' | sha256sum -c - && tar -xJf /tmp/rust.tar.xz -C /tmp && /tmp/rust-1.82.0-x86_64-unknown-linux-gnu/install.sh --prefix=/opt/rust --components=rustc,rust-std-x86_64-unknown-linux-gnu,cargo --disable-ldconfig
COPY crates/vendor.tar.gz /tmp/vendor.tar.gz
RUN mkdir -p /opt/crates && tar xzf /tmp/vendor.tar.gz -C /opt/crates
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 gcc=4:12.2.0-3 libc6-dev=2.36-9+deb12u14 pkg-config=1.8.1-1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8 PATH=/opt/rust/bin:$PATH
COPY --from=build /opt/rust /opt/rust
COPY --from=build /opt/crates /opt/crates
COPY fixture /app/ledgerline
RUN useradd -m -u 1000 agent && chown -R agent:agent /app && chmod -R a+rX,go-w /opt/crates && find /app/ledgerline /opt/crates -exec touch -h -d @946684800 {} +
RUN git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
