FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS fetch
ADD --checksum=sha256:428ae90f220d84f5e6a661aa4a9c03fbe6967135f98a70a694abdcb29110ff65 https://github.com/treeverse/lakeFS/releases/download/v1.50.0/lakeFS_1.50.0_Linux_x86_64.tar.gz /tmp/lakefs.tar.gz
RUN mkdir /unpack && tar xzf /tmp/lakefs.tar.gz -C /unpack
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
COPY --from=fetch /unpack/lakefs /unpack/lakectl /usr/local/bin/
COPY --from=fetch /unpack/LICENSE /usr/local/share/doc/lakefs/LICENSE
RUN useradd -m -s /bin/bash analyst && mkdir -p /app/out && chown analyst:analyst /app/out
COPY lakefs-state/ /var/tmp/lakefs-state/
COPY runs.csv lakectl.yaml SPEC.md /app/
COPY start-lakefs /usr/local/bin/start-lakefs
RUN lakefs_root=$(getent passwd 0 | cut -d: -f6) && chmod 711 "$lakefs_root" && mv /var/tmp/lakefs-state "$lakefs_root/lakefs" && chown -R analyst:analyst "$lakefs_root/lakefs" && chmod 755 /usr/local/bin/start-lakefs
RUN printf '[user]\n name = Analyst\n email = analyst@example.invalid\n' > /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
WORKDIR /app
RUN git config --system user.name Analyst && git config --system user.email analyst@example.invalid
USER analyst
