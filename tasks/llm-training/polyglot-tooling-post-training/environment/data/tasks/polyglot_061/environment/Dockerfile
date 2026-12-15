FROM golang:1.26-bookworm@sha256:dc40a13b61304647ed7e5d581d246b86413dfc29d63c6d018310feb93cd98fc0 AS build
RUN curl -fsSL https://github.com/go-graphite/go-carbon/archive/98a3eb70eb327c73f1eceedae26b34bfeb63740d.tar.gz -o /tmp/src.tgz && echo '42bfd9a08b10393f8b44be4f8a0c742afb1adc7f781de704f3310156f6c769ee  /tmp/src.tgz' | sha256sum -c - && mkdir /src && tar -xzf /tmp/src.tgz -C /src --strip-components=1
COPY stale.py /tmp/stale.py
RUN python3 /tmp/stale.py
WORKDIR /src
COPY package.sh /tmp/package.sh
RUN sh /tmp/package.sh && cd / && sha256sum release.deb > release.sha256
FROM golang:1.26-bookworm@sha256:dc40a13b61304647ed7e5d581d246b86413dfc29d63c6d018310feb93cd98fc0
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=build /src /app/source
COPY --from=build /release.deb /app/release.deb
COPY --from=build /release.sha256 /app/release.sha256
COPY --from=build /stale.json /app/workspace-sbom.json
COPY FORMAT.md /app/FORMAT.md
COPY manifest.json /app/manifest.json
RUN chown -R root:root /app && find /app -exec touch -h -d @1700000000 {} + && chown agent:agent /app
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
