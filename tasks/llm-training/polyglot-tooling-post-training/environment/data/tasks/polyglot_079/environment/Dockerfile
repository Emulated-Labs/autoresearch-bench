FROM node:20.15.1-bookworm-slim@sha256:b21bcf3e7b6e68d723eabedc6067974950941167b5d7a9e414bd5ac2011cd1c4 AS builder
RUN npm pack pnpm@9.4.0 --pack-destination /tmp
RUN node -e "const fs=require('fs'),c=require('crypto');if(c.createHash('sha512').update(fs.readFileSync('/tmp/pnpm-9.4.0.tgz')).digest('base64')!=='9Um4pSydK4U2di+ZwHIiBe/Fr5E+d4NdvMw7CwssqefcgCK3gGLBcpHEjoh0nHDOiOtadPH6jEv14Yu0bIvYOg==')process.exit(1)" && mkdir /pnpm && tar -xzf /tmp/pnpm-9.4.0.tgz -C /pnpm --strip-components=1
COPY fixture/ /fixture/
RUN find /fixture -exec touch -h -d @0 {} +
FROM node:20.15.1-bookworm-slim@sha256:b21bcf3e7b6e68d723eabedc6067974950941167b5d7a9e414bd5ac2011cd1c4
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
COPY --from=builder /pnpm /opt/pnpm
RUN ln -s /opt/pnpm/bin/pnpm.cjs /usr/local/bin/pnpm && chmod +x /opt/pnpm/bin/pnpm.cjs && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Developer' && git config --system user.email 'dev@example.invalid'
COPY --from=builder --chown=node:node /fixture/ /app/
RUN mkdir -p /app && chown node:node /app
ENV LANG=C.UTF-8 HOME=/home/node
WORKDIR /app
USER node
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER node
