FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
RUN pip install --no-cache-dir torch==2.2.2 filelock==4.2.4 typing-extensions==4.16.0 sympy==1.14.0 networkx==3.6.1 jinja2==3.1.6 fsspec==2026.9.0 MarkupSafe==3.0.3 mpmath==1.3.0 --index-url https://download.pytorch.org/whl/cpu
COPY generate.py /tmp/generate.py
RUN python /tmp/generate.py && find /generated -exec touch -h -d @946684800 {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN useradd -m -s /bin/bash agent && mkdir -p /app/out && chown agent:agent /app/out && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
ENV LANG=C.UTF-8
COPY --from=build /generated/run /app/run
COPY --from=build /generated/practice /app/practice
COPY SPEC.md /app/SPEC.md
WORKDIR /app
USER agent
