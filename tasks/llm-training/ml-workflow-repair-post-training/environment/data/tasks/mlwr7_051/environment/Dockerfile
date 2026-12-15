FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS base
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN pip install --no-cache-dir luigi==3.5.2 PyYAML==6.0.2 tornado==6.4.2 tenacity==8.5.0 python-daemon==3.1.2 lockfile==0.12.2 python-dateutil==2.9.0.post0 six==1.17.0 scikit-learn==1.5.2 numpy==2.1.3 scipy==1.14.1 joblib==1.4.2 threadpoolctl==3.5.0
RUN useradd --create-home --uid 1000 agent && printf '[user]\n\tname = Agent\n\temail = agent@example.invalid\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
FROM base AS builder
WORKDIR /app
COPY tasks.py /app/pipeline/tasks.py
COPY current.yaml /app/sweep_current.yaml
COPY old_a.yaml /app/sweeps_old/a.yaml
COPY old_b.yaml /app/sweeps_old/b.yaml
COPY build.py /tmp/build.py
RUN python /tmp/build.py > /tmp/build.log 2>&1 || (cat /tmp/build.log && false)
FROM base AS final
WORKDIR /app
COPY --from=builder /app/pipeline /app/pipeline
COPY --from=builder /app/sweep_current.yaml /app/sweep_current.yaml
COPY --from=builder /app/sweeps_old /app/sweeps_old
COPY --from=builder /app/outputs /app/outputs
RUN mkdir /app/out && chown agent:agent /app/out
RUN cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory "*" && git config --system core.pager cat && git config --system core.editor true
USER agent
