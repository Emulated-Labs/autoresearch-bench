FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS inputs
COPY fixtures/ /inputs/
RUN find /inputs -exec touch -h -d '2020-01-01 UTC' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN useradd -m -s /bin/bash agent && git config --system user.name Agent && git config --system user.email agent@example.invalid && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
RUN printf "numpy==1.26.4 --hash=sha256:666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5\n" > /tmp/requirements.txt && pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt && rm /tmp/requirements.txt
ENV LANG=C.UTF-8 HOME=/home/agent
WORKDIR /app
COPY --from=inputs /inputs/ /app/
COPY SPEC.md /app/SPEC.md
COPY NOTICE /app/NOTICE
RUN test -s /usr/local/lib/python3.11/site-packages/numpy-1.26.4.dist-info/LICENSE.txt && grep -q "Name: OpenBLAS" /usr/local/lib/python3.11/site-packages/numpy-1.26.4.dist-info/LICENSE.txt && grep -q "GCC RUNTIME LIBRARY EXCEPTION" /usr/local/lib/python3.11/site-packages/numpy-1.26.4.dist-info/LICENSE.txt
RUN mkdir /app/out && chown agent:agent /app/out && chmod 755 /app
USER agent
