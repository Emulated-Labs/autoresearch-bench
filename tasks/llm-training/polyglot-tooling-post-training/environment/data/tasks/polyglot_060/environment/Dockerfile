FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee AS build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates=20250419~deb12u2 git=1:2.39.5-0+deb12u3 curl=7.88.1-10+deb12u15 python3=3.11.2-1+b1 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://codeload.github.com/ably/ably-pubsub-js/tar.gz/be23ba16ef91aba35c7ce4cb0e234f73bc408ee2 -o /tmp/source.tar.gz && echo '73efbcca4ba80738d03768f7c619d9c89ac322bb2c7e59823eff42fdc85217fa  /tmp/source.tar.gz' | sha256sum -c - && mkdir /src && tar xzf /tmp/source.tar.gz -C /src --strip-components=1
WORKDIR /src
RUN npm ci --ignore-scripts --no-audit --no-fund && npm run build:packages
RUN node -e "const fs=require('fs'); for (const f of ['package.json','package-lock.json','packages/device/package.json']) {let x=JSON.parse(fs.readFileSync(f)); if(f==='package.json') x.devDependencies['@ably/pubsub-core']='3.0.0'; else if(f==='package-lock.json'){x.packages[''].devDependencies['@ably/pubsub-core']='3.0.0'; delete x.packages['packages/device'].dependencies['@ably/pubsub-core'];} else delete x.dependencies['@ably/pubsub-core']; fs.writeFileSync(f,JSON.stringify(x,null,2)+'\\n');}" && rm -rf /src/node_modules && find /src -exec touch -h -d @946684800 {} +
FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee
RUN apt-get update && apt-get install -y --no-install-recommends git=1:2.39.5-0+deb12u3 bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3=3.11.2-1+b1 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
RUN useradd -m -s /bin/bash agent && mkdir /app && chown agent:agent /app && git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
COPY --from=build --chown=root:root /src /app/repo
COPY FORMAT.md /app/FORMAT.md
COPY consumers /app/consumers
RUN find /app/consumers -exec touch -h -d @946684800 {} + && touch -d @946684800 /app/FORMAT.md
WORKDIR /app
USER agent
# correction: a login shell (Terminus 2's terminal) keeps the image's PATH, which /etc/profile would reset
USER root
RUN printf 'export PATH="%s"\n' "$PATH" > /etc/profile.d/00-image-path.sh
USER agent
