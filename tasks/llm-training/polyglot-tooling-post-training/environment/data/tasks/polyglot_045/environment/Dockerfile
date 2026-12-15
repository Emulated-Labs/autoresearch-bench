FROM golang:1.23-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db AS build
COPY build.py /build/build.py
RUN python3 /build/build.py
FROM golang:1.23-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent
RUN git config --system user.name Agent && git config --system user.email agent@example.org && git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true
COPY --from=build /build/out /app
RUN chown -R root:root /app && chmod -R a-w /app && chown agent:agent /app && chmod 755 /app && mkdir -p /app/work && chown agent:agent /app/work && touch /app/answer.json && chown agent:agent /app/answer.json
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
