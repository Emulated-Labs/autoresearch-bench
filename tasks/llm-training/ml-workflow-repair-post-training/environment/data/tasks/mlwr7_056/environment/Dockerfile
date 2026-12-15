FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
COPY exports /fixtures/exports
RUN find /fixtures -exec touch -h -d @946684800 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --no-deps 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu' --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir 'safetensors==0.5.3' 'numpy==1.26.4' 'pillow==11.1.0' 'filelock==3.16.1' 'typing-extensions==4.12.2' 'networkx==3.4.2' 'jinja2==3.1.5' 'sympy==1.13.1' 'fsspec==2024.12.0' 'pandas==2.2.3' 'python-dateutil==2.9.0.post0' 'pytz==2024.2' 'tzdata==2024.2' 'six==1.17.0' 'MarkupSafe==3.0.2' 'mpmath==1.3.0'
RUN useradd -m -u 1000 agent && mkdir -p /app/out && chown agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=build /fixtures/exports /app/exports
COPY SPEC.md learner_reader.py /app/
RUN chmod -R a-w /app/exports /app/SPEC.md /app/learner_reader.py
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
