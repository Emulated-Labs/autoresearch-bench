FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY adapter/ /inputs/adapter/
COPY base/ /inputs/base/
RUN find /inputs -exec touch -h -d @946684800 {} +

FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir safetensors==0.4.5 numpy==1.26.4 filelock==4.2.4 fsspec==2026.9.0 Jinja2==3.1.6 MarkupSafe==3.0.3 mpmath==1.3.0 networkx==3.6.1 packaging==26.3 sympy==1.13.1 typing_extensions==4.16.0
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && su agent -c 'git config --global user.name Agent && git config --global user.email agent@example.invalid' && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=inputs /inputs/adapter /app/adapter
COPY --from=inputs /inputs/base /app/base
WORKDIR /app
USER agent
