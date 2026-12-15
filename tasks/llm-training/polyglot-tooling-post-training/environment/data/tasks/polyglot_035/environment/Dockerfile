FROM node:24-bookworm-slim@sha256:dc26ae92c9fb15cf6b1d63e20f0944b2efe0f115b20e00be48fb23fceb061c54 AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl=7.88.1-10+deb12u15 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://github.com/OpenVidu/openvidu/archive/a834cbc86970ab50d8c510dcc2dfe83d7ac0ca80.tar.gz -o /tmp/source.tar.gz && echo 'e6b50a531c9b4eaf61298f98eabdded7ef9a25fe61510b5a86f3c777595dced0  /tmp/source.tar.gz' | sha256sum -c - && mkdir /source && tar xzf /tmp/source.tar.gz -C /source --strip-components=1
RUN npm install -g pnpm@12.11.2 && cd /source/openvidu-dashboard && pnpm install --frozen-lockfile --filter @openvidu-dashboard/typings
FROM node:24-bookworm-slim@sha256:dc26ae92c9fb15cf6b1d63e20f0944b2efe0f115b20e00be48fb23fceb061c54
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
COPY --from=build /source /app/source
COPY --from=build /usr/local/lib/node_modules/pnpm /usr/local/lib/node_modules/pnpm
RUN chmod a+x /usr/local/lib/node_modules/pnpm/bin/pnpm.mjs && ln -s /usr/local/lib/node_modules/pnpm/bin/pnpm.mjs /usr/local/bin/pnpm && useradd -m -s /bin/bash agent && chown agent:agent /app && chmod -R a+rX /app/source && git config --system user.name Agent && git config --system user.email agent@example.invalid && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY GRAPH.md /app/GRAPH.md
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
