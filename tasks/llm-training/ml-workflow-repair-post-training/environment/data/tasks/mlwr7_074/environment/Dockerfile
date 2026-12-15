FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS base
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 python3-torch=1.13.1+dfsg-4 python3-numpy=1:1.24.2-1+deb12u1 g''it=1:2.39.5-0+deb12u3 ca-certificates=20250419~deb12u2 curl=7.88.1-10+deb12u15 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN useradd -m -s /bin/bash agent && g''it config --system --add safe.directory '*' && g''it config --system core.pager cat && g''it config --system core.editor true && g''it config --system user.name Agent && g''it config --system user.email agent@example.invalid
FROM base AS build
RUN mkdir -p /opt/scheduler /data && curl -fsSL https://raw.githubusercontent.com/huggingface/pytorch-image-models/e44f14d7d2f557b9f3add82ee4f1ed2beefbb30d/timm/scheduler/scheduler.py -o /opt/scheduler/scheduler.py && curl -fsSL https://raw.githubusercontent.com/huggingface/pytorch-image-models/e44f14d7d2f557b9f3add82ee4f1ed2beefbb30d/timm/scheduler/cosine_lr.py -o /opt/scheduler/cosine_lr.py && curl -fsSL https://raw.githubusercontent.com/huggingface/pytorch-image-models/e44f14d7d2f557b9f3add82ee4f1ed2beefbb30d/LICENSE -o /opt/scheduler/LICENSE && touch /opt/scheduler/__init__.py
COPY make_data.py /tmp/make_data.py
RUN /usr/bin/python3 /tmp/make_data.py && find /data /opt/scheduler -exec touch -h -d '2020-01-01 UTC' {} +
FROM base AS final
RUN git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.invalid
COPY --from=build /opt/scheduler /opt/scheduler
COPY --from=build /data /app
RUN chown -R root:root /app /opt/scheduler && chmod -R a-w /app /opt/scheduler && mkdir /app/out && chown agent:agent /app/out
WORKDIR /app
USER agent
