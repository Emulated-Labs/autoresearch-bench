FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS builder
RUN pip install --no-cache-dir numpy==1.26.4
COPY generate.py /build/generate.py
RUN python /build/generate.py && find /out -exec touch -t 202001010000 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 safetensors==0.5.3 gguf==0.17.1 tqdm==4.67.1 PyYAML==6.0.2
ENV LANG=C.UTF-8
RUN useradd -m -u 1000 agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.org
WORKDIR /app
COPY --from=builder /out/model.gguf /out/model.safetensors /app/
COPY SPEC.md /app/SPEC.md
COPY tensor-dump /usr/local/bin/tensor-dump
RUN chmod 755 /usr/local/bin/tensor-dump
RUN chmod 444 /app/model.gguf /app/model.safetensors /app/SPEC.md && chown agent:agent /app
USER agent
