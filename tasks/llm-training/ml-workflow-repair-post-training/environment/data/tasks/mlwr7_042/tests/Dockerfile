FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
RUN pip install --no-cache-dir numpy==2.2.6 safetensors==0.5.3
RUN pip install --no-cache-dir torch==2.7.1+cpu filelock==4.2.4 typing-extensions==4.16.0 setuptools==78.1.0 sympy==1.14.0 networkx==3.7 jinja2==3.1.6 fsspec==2026.9.0 mpmath==1.3.0 MarkupSafe==3.0.3 --no-deps --index-url https://download.pytorch.org/whl/cpu
COPY checker.py architecture.py expected.npz cases.npz test.sh /tests/
