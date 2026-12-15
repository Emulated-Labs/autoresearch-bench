FROM debian@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS base
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 golang-go=2:1.19~1 golang-1.19-go=1.19.8-2 golang-1.19-src=1.19.8-2 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version
FROM base AS build
COPY project /src/lantern
RUN find /src/lantern -exec touch -h -d @0 {} +
FROM base AS final
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app && touch /app/answer.json && chown -R agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
COPY --from=build --chown=agent:agent /src/lantern /app/lantern
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
