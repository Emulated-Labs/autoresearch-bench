# syntax=docker/dockerfile:1
FROM node:22.11.0-bookworm-slim@sha256:f035ba7ffee18f67200e2eb8018e0f13c954ec16338f264940f701997e3c12da AS builder
RUN npm install -g pnpm@10.18.3
COPY warm/locks /warm/locks
COPY warm/patches /warm/patches
RUN set -e; for l in a b; do mkdir -p /warm/$l; cp /warm/locks/$l.yaml /warm/$l/pnpm-lock.yaml; cp -r /warm/patches /warm/$l/patches; \
      echo '{"name":"warm","version":"0.0.0"}' > /warm/$l/package.json; (cd /warm/$l && pnpm fetch --store-dir /opt/pnpm-store); done

FROM node:22.11.0-bookworm-slim@sha256:f035ba7ffee18f67200e2eb8018e0f13c954ec16338f264940f701997e3c12da
ENV LANG=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 \
      python3=3.11.2-1+b1 python3-yaml=6.0-3+b2 git=1:2.39.5-0+deb12u3 ca-certificates=20250419~deb12u2 \
 && tmux -V && asciinema --version \
 && rm -rf /var/lib/apt/lists/* \
 && npm install -g pnpm@10.18.3 \
 && useradd -m -u 1001 -s /bin/bash agent
COPY --from=builder /opt/pnpm-store /opt/pnpm-store
COPY warm/metadata-v1.3 /opt/pnpm-cache/metadata-v1.3
ENV npm_config_store_dir=/opt/pnpm-store \
    npm_config_cache_dir=/opt/pnpm-cache \
    npm_config_update_notifier=false
COPY repo /app/repo
COPY SPEC.md /app/SPEC.md
RUN printf '[user]\n\tname = Dev\n\temail = dev@example.invalid\n' > /home/agent/.gitconfig \
 && cat /home/agent/.gitconfig >> /etc/gitconfig \
 && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true \
 && chown -R agent:agent /app /home/agent /opt/pnpm-store /opt/pnpm-cache \
 && find /app /opt/pnpm-cache -exec touch -h -d @1700000000 {} + \
 && chmod 1777 /tmp
USER agent
ENV HOME=/home/agent
WORKDIR /app
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
