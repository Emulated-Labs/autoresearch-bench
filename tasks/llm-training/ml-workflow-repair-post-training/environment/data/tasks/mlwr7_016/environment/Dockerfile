FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 pillow==10.4.0
COPY generate.py /build/generate.py
RUN python /build/generate.py && find /build/data -exec touch -h -d @946684800 {} +
ADD --checksum=sha256:0a5ae1111a91fc5fe524f43e821fd4f933500a6fec58b7ab1cac4ff6def67673 https://codeload.github.com/open-edge-platform/anomalib/tar.gz/7d6b89c173e98611dfbcfd0256647598c42dc002 /tmp/source.tar.gz
RUN mkdir -p /build/anomalib && tar -xzf /tmp/source.tar.gz -C /build/anomalib --strip-components=1 && find /build/anomalib -exec touch -h -d @946684800 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 pillow==10.4.0
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && printf '[user]\n    name = Agent\n    email = agent@example.com\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=build /build/data/ /app/
COPY --from=build /build/anomalib/ /opt/anomalib/
COPY SPEC.md /app/SPEC.md
RUN find /app -exec touch -h -d @946684800 {} +
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
