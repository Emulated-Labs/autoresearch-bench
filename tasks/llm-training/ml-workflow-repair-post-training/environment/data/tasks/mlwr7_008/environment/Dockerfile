FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
RUN pip install --no-cache-dir lifelines==0.29.0 numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 autograd==1.9.1 autograd-gamma==0.5.0 contourpy==1.3.3 cycler==0.12.1 fonttools==4.68.0 formulaic==1.2.2 interface-meta==2.0.1 kiwisolver==1.5.1 matplotlib==3.11.2 narwhals==2.28.0 pillow==13.0.0 pyparsing==3.3.3 python-dateutil==4.0.0 pytz==2026.6 typing-extensions==4.16.0 tzdata==2026.6 wrapt==2.5.2
COPY generate.py /tmp/generate.py
RUN python /tmp/generate.py && find /generated -exec touch -h -d '2020-01-01 UTC' {} +
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=build /generated /app
COPY SPEC.md /app/SPEC.md
RUN useradd -m -u 1000 agent && mkdir -p /app/out && chown agent:agent /app/out && printf '[user]\n\tname = Agent\n\temail = agent@example.com\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && touch -d '2020-01-01 UTC' /app/SPEC.md
ENV LANG=C.UTF-8
WORKDIR /app
USER agent
