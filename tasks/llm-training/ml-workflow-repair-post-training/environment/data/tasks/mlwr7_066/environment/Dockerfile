FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS build
WORKDIR /build
COPY generate.py /build/generate.py
RUN python /build/generate.py
RUN python -c "import urllib.request,hashlib; u='https://huggingface.co/optimum/distilbert-base-uncased-finetuned-sst-2-english/resolve/4fddcd234d65e78d9de14e8ac55c32035bf9f1ee/model.onnx'; p='/build/model.onnx'; urllib.request.urlretrieve(u,p); assert hashlib.sha256(open(p,'rb').read()).hexdigest()=='d59a5577be6a248acf73055c5c81a7a05fc436548f302c7847a6cd1164b0c216'"
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 onnxruntime==1.20.1 fastapi==0.115.6 annotated-types==0.8.0 anyio==4.16.0 coloredlogs==15.0.1 flatbuffers==25.12.19 humanfriendly==10.0 idna==3.20 mpmath==1.3.0 protobuf==7.36.2 pydantic==2.14.3 pydantic-core==2.50.4 starlette==0.41.3 sympy==1.14.0 typing-extensions==4.16.0 typing-inspection==0.4.5
RUN useradd -m -u 1000 agent && mkdir -p /app/out /app/server && chown -R agent:agent /app/out && printf '[user]\n name = Agent\n email = agent@example.invalid\n' > /home/agent/.gitconfig && cat /home/agent/.gitconfig >> /etc/gitconfig && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true
COPY --from=build /build/model.onnx /app/model.onnx
COPY --from=build /build/requests.jsonl /app/requests.jsonl
COPY app.py /app/server/app.py
COPY config.yaml /app/server/config.yaml
COPY SPEC.md /app/SPEC.md
COPY MODEL_LICENSE /app/MODEL_LICENSE
RUN touch -d '2020-01-01 UTC' /app/model.onnx /app/requests.jsonl /app/server/app.py /app/server/config.yaml /app/SPEC.md
WORKDIR /app
USER agent
