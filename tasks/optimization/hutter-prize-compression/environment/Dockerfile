# The agent's container
#
#   /app/               the agent's working directory (it starts here)
#     enwik8-25mb       given: the corpus, the first 25,000,000 bytes of enwik8
#     measure.sh        given: the grader's measurement, to read (it needs root and the grading
#                       image's two accounts, so it runs only in a grade)
#     launch.py         given: what measure.sh starts each of a codec's programs through
#     score.py          given: the size that is scored
#     solution/         the codec's source, which is what `submit` sends. It starts empty
#       build.sh        the agent writes it: it has to build ./compress and ./decompress
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: gcc, make, cmake, Rust and Python 3 with NumPy, the corpus, and the grader's
# three files. The compression programs are not installed, so a codec cannot call one here and then
# fail in a grade. The grading image removes the same set, and measure.sh makes what the base image
# still carries (gzip for dpkg, the libraries gcc links) unreadable to the codec during a grade.
#
# What is pinned: the base image by digest, the rustup installer by version and sha256, the Rust
# toolchain and NumPy by version, and the Debian packages by the day of the archive they come from
# (DEBIAN_SNAPSHOT, the same day in environment/Dockerfile and in tests/Dockerfile). The score
# counts the bytes of the decompressor, and another version of the compiler or of the C library
# can change them, so both images have to hold the same ones, and keep them.
ARG BASE_IMAGE=python:3.11-slim-bookworm@sha256:0bee7276f83efd4a1ee05bbbf4281d95ed28e079220a9457f25a93e3f1e3c31b
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PATH=/usr/local/cargo/bin:/usr/local/bin:${PATH}

# Debian's archive as it was on one day, so that gcc, the C library and the rest are the versions
# the grading image has, whenever either image is built.
ARG DEBIAN_SNAPSHOT=20261101T000000Z
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm main" > /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm-updates main" >> /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT} bookworm-security main" >> /etc/apt/sources.list \
    && printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "5";\n' > /etc/apt/apt.conf.d/99snapshot

# util-linux (setpriv, flock) is what arx's tools need. The rest is the toolchain.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake make git curl ca-certificates unzip \
        time bc procps util-linux vim tmux jq htop \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /usr/bin/xz /usr/bin/unxz /usr/bin/xzcat /usr/bin/lzma /usr/bin/unlzma /usr/bin/lzcat \
             /usr/bin/xzcmp /usr/bin/xzdiff /usr/bin/xzgrep /usr/bin/xzegrep /usr/bin/xzfgrep \
             /usr/bin/xzless /usr/bin/xzmore /usr/bin/zstd /usr/bin/unzstd /usr/bin/zstdcat \
             /usr/bin/bzip2 /usr/bin/bunzip2 /usr/bin/bzcat /usr/bin/bzip2recover \
             /usr/bin/bzcmp /usr/bin/bzdiff /usr/bin/bzgrep /usr/bin/bzegrep /usr/bin/bzfgrep \
             /usr/bin/bzless /usr/bin/bzmore /usr/bin/pigz /usr/bin/brotli /usr/bin/lz4 /usr/bin/zpaq \
    && for command_name in xz zstd bzip2 pigz brotli lz4 zpaq; do \
           ! command -v "${command_name}" || exit 1; \
       done

RUN pip install --no-cache-dir numpy==2.4.6

# The installer is the versioned rustup-init program, checked against its published sha256 before
# it runs.
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo
ARG RUSTUP_VERSION=1.27.1
ARG RUSTUP_SHA256=6aeece6993e902708983b209d04c0d1dbb14ebb405ddb87def578d41f920f56d
RUN curl -fsSL -o /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.98.0 --no-modify-path \
    && rm /tmp/rustup-init \
    && chmod -R a+rX /usr/local/rustup /usr/local/cargo \
    && rustc --version

# The corpus is the first 25,000,000 bytes of enwik8. The rest of the file never enters the image.
ARG ENWIK8_URL=https://mattmahoney.net/dc/enwik8.zip
ARG ENWIK8_SHA256=2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8
ARG ENWIK8_25MB_SHA256=1591a85112ee361984a30f88fe04036e13deb11e24b6d033ef1a30684b5eb163
RUN mkdir -p /app \
    && curl -fsSL -o /tmp/enwik8.zip "${ENWIK8_URL}" \
    && unzip -q /tmp/enwik8.zip -d /tmp \
    && rm /tmp/enwik8.zip \
    && echo "${ENWIK8_SHA256}  /tmp/enwik8" | sha256sum -c - \
    && head -c 25000000 /tmp/enwik8 > /app/enwik8-25mb \
    && rm /tmp/enwik8 \
    && echo "${ENWIK8_25MB_SHA256}  /app/enwik8-25mb" | sha256sum -c -

RUN useradd --create-home --shell /bin/bash agent

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
COPY measure.sh launch.py score.py /app/
RUN chmod a-w /app/measure.sh /app/launch.py /app/score.py /app/enwik8-25mb \
    && chmod 1777 /app \
    && mkdir /app/solution \
    && chown agent:agent /app/solution

WORKDIR /app
CMD ["sleep", "infinity"]
