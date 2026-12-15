FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5 AS base
ENV LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends bash=5.2.15-2+b13 tmux=3.3a-3 asciinema=2.2.0-1 git=1:2.39.5-0+deb12u3 && rm -rf /var/lib/apt/lists/* && tmux -V && asciinema --version
RUN pip install --no-cache-dir onnx==1.17.0 onnxruntime==1.19.2 numpy==1.26.4 protobuf==5.29.5 packaging==24.2 sympy==1.13.3 mpmath==1.3.0 flatbuffers==24.3.25 coloredlogs==15.0.1 humanfriendly==10.0
FROM base AS build
WORKDIR /build
RUN python -c "import urllib.request,hashlib; u='https://huggingface.co/Xenova/pythia-70m/resolve/81473e94735595de46f20df6446c5d8b513f4a99/onnx/model.onnx'; urllib.request.urlretrieve(u,'model.onnx'); assert hashlib.sha256(open('model.onnx','rb').read()).hexdigest()=='083786476da05cb5bfc07163f1fb16cfdd7f16de4a8de17e4bead18018337c35'"
COPY prepare.py /build/prepare.py
RUN python /build/prepare.py
FROM base AS final
RUN useradd -m -u 1000 agent && mkdir -p /app/out && chown -R agent:agent /app && git config --system --add safe.directory '*' && git config --system core.pager cat && git config --system core.editor true && git config --system user.name Agent && git config --system user.email agent@example.com
COPY --from=build /build/input.onnx /app/model.onnx
COPY --from=build /build/chain.onnx /app/practice/chain.onnx
COPY SPEC.md /app/SPEC.md
RUN touch -d '2000-01-01 UTC' /app/model.onnx /app/SPEC.md /app/practice/chain.onnx && chmod 444 /app/model.onnx /app/SPEC.md /app/practice/chain.onnx
WORKDIR /app
USER agent
