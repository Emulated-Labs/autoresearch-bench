FROM rust@sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4 AS build
COPY repo/ /stage/atlas/
RUN cd /stage/atlas && cargo generate-lockfile --offline && find /stage/atlas -exec touch -h -d '@1700000000' {} +
FROM rust@sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app && chown agent:agent /app && printf '[user]\n\tname = Atlas Agent\n\temail = agent@example.invalid\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=build /stage/atlas /app/atlas
RUN chown -R agent:agent /app/atlas
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
