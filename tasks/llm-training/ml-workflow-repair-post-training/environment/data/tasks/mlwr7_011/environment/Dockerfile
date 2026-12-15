FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY fixtures/ /fixtures/
RUN find /fixtures -exec touch -h -d '2020-01-01T00:00:00Z' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version
RUN pip install --no-cache-dir geopandas==1.0.1 shapely==2.0.7 pyproj==3.6.1 pyogrio==0.10.0 numpy==1.26.4 pandas==2.2.3 packaging==24.2 certifi==2024.12.14 python-dateutil==2.9.0.post0 pytz==2024.2 tzdata==2024.2 six==1.17.0
RUN useradd -m -s /bin/bash worker && mkdir -p /app/out && chown worker:worker /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Worker && git config --system user.email worker@example.org
COPY --from=inputs /fixtures/ /app/
ENV LANG=C.UTF-8
WORKDIR /app
USER worker
