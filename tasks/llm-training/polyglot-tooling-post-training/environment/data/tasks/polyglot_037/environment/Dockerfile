# Stage 1: assembles the repository, the offline module proxy and the committed vendor tree.
# Only the results are copied into the work image.
FROM golang:1.23.4-bookworm@sha256:95db116434e3f21a2a15600ffc7169bf380c6bfd021b154d106fcb346721c277 AS build
COPY src /tmp/src
COPY build/mkproxy /tmp/mkproxy-src
COPY build/stage1.sh /tmp/stage1.sh
RUN bash /tmp/stage1.sh

# Stage 2: the work image.
FROM golang:1.23.4-bookworm@sha256:95db116434e3f21a2a15600ffc7169bf380c6bfd021b154d106fcb346721c277
ENV LANG=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 \
 && rm -rf /var/lib/apt/lists/* \
 && tmux -V && asciinema --version \
 && useradd --create-home --uid 1000 --shell /bin/bash agent

COPY --from=build /app/repo /app/repo
COPY --from=build /proxy /app/proxy
COPY ANSWER_FORMAT.md /app/ANSWER_FORMAT.md
RUN chown -R agent:agent /app/repo \
 && chmod 0777 /app \
 && chmod -R a+rX,go-w /app/proxy \
 && mkdir -p /go/pkg && chmod -R 0777 /go \
 && printf '[user]\n\tname = agent\n\temail = agent@example.com\n' > /home/agent/.gitconfig \
 && chown agent:agent /home/agent/.gitconfig \
 && cat /home/agent/.gitconfig >> /etc/gitconfig \
 && git config --system --add safe.directory '*' \
 && git config --system core.pager cat \
 && git config --system core.editor true \
 && find /app -exec touch -h -d @1700000000 {} +

ENV GOPROXY=file:///app/proxy GOSUMDB=off GOTOOLCHAIN=local
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
