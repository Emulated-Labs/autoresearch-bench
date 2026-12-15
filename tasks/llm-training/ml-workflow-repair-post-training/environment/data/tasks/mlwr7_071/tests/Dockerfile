FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5
RUN pip install --no-cache-dir onnx==1.17.0 onnxruntime==1.19.2 numpy==1.26.4 protobuf==5.29.5 packaging==24.2 sympy==1.13.3 mpmath==1.3.0 flatbuffers==24.3.25 coloredlogs==15.0.1 humanfriendly==10.0
COPY checker.py expected.json cases.npz test.sh /tests/
