FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS base
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
FROM base AS builder
RUN pip install --no-cache-dir sacred==0.8.7 scikit-learn==1.5.2 numpy==1.26.4 scipy==1.13.1 docopt-ng==0.9.0 jsonpickle==4.1.4 munch==4.0.0 wrapt==1.17.3 py-cpuinfo==9.0.0 colorama==0.4.6 GitPython==3.2.1 gitdb==4.0.12 smmap==5.0.3 joblib==1.6.0 threadpoolctl==3.8.0 cloudpickle==3.1.2
COPY generate.py /generate.py
RUN python /generate.py
FROM base
RUN pip install --no-cache-dir sacred==0.8.7 scikit-learn==1.5.2 numpy==1.26.4 scipy==1.13.1 docopt-ng==0.9.0 jsonpickle==4.1.4 munch==4.0.0 wrapt==1.17.3 py-cpuinfo==9.0.0 colorama==0.4.6 GitPython==3.2.1 gitdb==4.0.12 smmap==5.0.3 joblib==1.6.0 threadpoolctl==3.8.0 cloudpickle==3.1.2 && useradd -m -s /bin/bash agent && mkdir -p /app && chown agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name 'Research Team' && git config --system user.email 'team@example.org'
COPY --from=builder /build/repo /app/repo
COPY --from=builder /build/runs /app/runs
COPY --from=builder /build/practice /app/practice
WORKDIR /app
USER agent
