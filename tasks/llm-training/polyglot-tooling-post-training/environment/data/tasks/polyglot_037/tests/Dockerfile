# The judge image: its own container, no network, root.
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3=3.11.2-1+b1 \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /logs/verifier /app
COPY test.sh check.py expected.json /tests/
RUN chmod -R go-rwx /tests && chmod 0755 /tests/test.sh
CMD ["/tests/test.sh"]
