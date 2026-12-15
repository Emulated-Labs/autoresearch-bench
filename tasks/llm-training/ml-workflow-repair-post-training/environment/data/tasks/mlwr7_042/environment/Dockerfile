FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.2.6 safetensors==0.5.3 && pip install --no-cache-dir torch==2.7.1+cpu filelock==4.2.4 typing-extensions==4.16.0 setuptools==78.1.0 sympy==1.14.0 networkx==3.7 jinja2==3.1.6 fsspec==2026.9.0 mpmath==1.3.0 MarkupSafe==3.0.3 --no-deps --index-url https://download.pytorch.org/whl/cpu
ENV LANG=C.UTF-8
FROM base AS final
RUN useradd -m -s /bin/bash agent && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
WORKDIR /app
COPY torch_model.py SPEC.md weights.npz feats.npy ref_out.npy /app/
COPY practice/ /app/practice/
RUN chmod 444 /app/torch_model.py /app/SPEC.md /app/weights.npz /app/feats.npy /app/ref_out.npy && chmod -R a-w /app/practice && find /app/practice -exec touch -d '2020-01-01 UTC' {} + && mkdir /app/out && chown agent:agent /app/out && touch -d '2020-01-01 UTC' /app/torch_model.py /app/SPEC.md /app/weights.npz /app/feats.npy /app/ref_out.npy
USER agent
