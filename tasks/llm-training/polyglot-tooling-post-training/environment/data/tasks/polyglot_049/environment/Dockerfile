FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS inputs
COPY suite/ /inputs/suite/
RUN find /inputs -exec touch -h -d @946684800 {} +
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 rustc=1.63.0+dfsg1-2 cargo=0.66.0+ds1-1 && tmux -V && asciinema --version
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir -p /app && chown agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
COPY --from=inputs /inputs/suite/ /app/suite/
RUN chmod -R a-w /app/suite
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
