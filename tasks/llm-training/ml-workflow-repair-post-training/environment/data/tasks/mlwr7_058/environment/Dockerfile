FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS build
RUN apt-get update && apt-get install -y --no-install-recommends python3=3.11.2-1+b1 ca-certificates=20250419~deb12u2 curl=7.88.1-10+deb12u15 && rm -rf /var/lib/apt/lists/*
COPY generate.py /build/generate.py
RUN python3 /build/generate.py && find /build/input -exec touch -h -d '2024-01-01 UTC' {} +
RUN curl -fL https://github.com/slok/sloth/releases/download/v0.16.0/sloth-linux-amd64 -o /build/sloth && echo '1cecaa50853abbb3669a928612b523df8174d258ea6f2a3c8f048e5fc5af90b2  /build/sloth' | sha256sum -c - && chmod 755 /build/sloth
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && mkdir -p /app/out && chown agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com && git config --global user.name Agent && git config --global user.email agent@example.com && cp /root/.gitconfig /home/agent/.gitconfig && chown agent:agent /home/agent/.gitconfig
COPY --from=build /build/input/ /app/
COPY --from=build /build/sloth /usr/local/bin/sloth
COPY SPEC.md /app/SPEC.md
COPY SLOTH-LICENSE.txt /usr/share/doc/sloth/LICENSE
COPY SLOTH-THIRD-PARTY-NOTICES.txt /usr/share/doc/sloth/THIRD_PARTY_NOTICES
WORKDIR /app
USER agent
