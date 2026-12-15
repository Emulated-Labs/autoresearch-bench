FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
COPY generate.py /build/generate.py
RUN python /build/generate.py && find /build/data -exec touch -h -d @946684800 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN printf '%s\n' 'networkx==3.3 --hash=sha256:28575580c6ebdaf4505b22c6256a2b9de86b316dc63ba9e93abde3d78dfdbcf2' > /tmp/requirements.txt && pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt && rm /tmp/requirements.txt
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
ENV LANG=C.UTF-8
COPY --from=build /build/data/ /app/
COPY SPEC.md /app/SPEC.md
RUN mkdir -p /app/out && chown agent:agent /app/out && touch -d @946684800 /app/SPEC.md
WORKDIR /app
USER agent
