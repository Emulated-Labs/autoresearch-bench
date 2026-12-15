FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS source
RUN apt-get update && apt-get install -y --no-install-recommends curl=7.88.1-10+deb12u15 ca-certificates=20250419~deb12u2
RUN curl -fsSL https://github.com/jpmorganchase/salt-ds/archive/bab471a21170b0b1a2103eaaa2daf1020e563a3f.tar.gz -o /tmp/src.tar.gz && echo '6779e9f815ffe84b6c2e28736e382ba926887c72dd8724ea5fb67a3419697200  /tmp/src.tar.gz' | sha256sum -c - && mkdir /src && tar -xzf /tmp/src.tar.gz -C /src --strip-components=1
COPY contract.json /src/contract.json
RUN find /src -exec touch -h -d @0 {} +
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system user.name "Workspace Agent" && git config --system user.email "agent@example.invalid" && git config --system core.pager cat && git config --system core.editor true
ENV LANG=C.UTF-8
COPY --from=source /src /app/salt
WORKDIR /app
RUN chown agent:agent /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
