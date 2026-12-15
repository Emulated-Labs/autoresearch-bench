FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
COPY . /tests/
RUN chmod -R go-rwx /tests && cp /tests/inspect_checkpoint.py /tmp/inspect_checkpoint.py && chmod 755 /tmp/inspect_checkpoint.py
