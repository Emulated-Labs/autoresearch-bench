FROM debian@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS unpack
COPY sdk.tgz /tmp/sdk.tgz
RUN echo '1b4aed048b6f399f0c04d8358d3deb3665f79cbe61808b6f458370e42e3be3f3  /tmp/sdk.tgz' | sha256sum -c - && mkdir /sdk && tar -xzf /tmp/sdk.tgz -C /sdk --strip-components=1 && find /sdk -exec touch -h -d @1700000000 {} +
FROM debian@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
COPY --from=unpack /sdk /app/sdk
COPY POLICY.md changes.json /app/
RUN chown -R root:root /app/sdk /app/POLICY.md /app/changes.json && chmod -R a-w /app/sdk /app/POLICY.md /app/changes.json && chown agent:agent /app
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
