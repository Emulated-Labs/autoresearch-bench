FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS sources
RUN python3 -c "import urllib.request; urllib.request.urlretrieve('https://github.com/gradio-app/gradio/archive/3cfd634382605313838b3d1bd23d1ac7df32473a.tar.gz', '/tmp/src.tar.gz')" && echo '57de732986f21806ad3c32e3945c177ecdbfa771600aa6cbb3e90a79994c47c2  /tmp/src.tar.gz' | sha256sum -c - && mkdir /src && tar xzf /tmp/src.tar.gz -C /src --strip-components=1
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && useradd -m -s /bin/bash agent && git config --system user.name Agent && git config --system user.email agent@example.com && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=sources /src/gradio/queueing.py /opt/gradio/queueing.py
COPY --from=sources /src/LICENSE /opt/gradio/LICENSE
COPY app.py arrivals.csv batch_cost.csv SPEC.md /app/
COPY practice/ /app/practice/
RUN mkdir -p /app/out && chown agent:agent /app/out && find /app /opt/gradio -exec touch -h -d '2024-01-01 UTC' {} +
WORKDIR /app
USER agent
