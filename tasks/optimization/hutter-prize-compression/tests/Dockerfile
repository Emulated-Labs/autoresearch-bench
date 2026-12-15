# The grading container
#
#   /tests/                 this folder, root's alone
#     test.sh, grade.py     the grade
#     measure.sh            checks its own set-up, then scans, builds and runs a codec under the limits
#                           and checks the round trip
#     launch.py             starts each of a codec's programs with the system calls that keep data in
#                           the kernel refused
#     score.py              the size that is scored
#   /app/enwik8-25mb        the corpus, at the path the agent has it: root's, and readable by the
#                           compress account alone
#   /app/solution/          what the agent sent, unpacked where the agent had it
#     build.sh              builds ./compress and ./decompress
#   /scratch/               root's: measure.sh gives each of the two accounts a folder of its own here
#   /logs/verifier/         where grade.py writes reward.json, report.txt and report.json, and
#                           measure.sh its log, its self-check and its measurements
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                   the agent's working directory: enwik8-25mb, measure.sh, launch.py,
#                           score.py, and solution/ (the codec's source), which is what is sent
#
# The grading image: the corpus, the same toolchain as the agent's image (a grade builds the codec
# from source), the two accounts a codec runs under (compress and decompress) and what measure.sh
# needs to run it under them (setpriv, time, ps). The compression programs are removed, as
# they are in the agent's image.
#
# What is pinned: the base image by digest, the rustup installer by version and sha256, the Rust
# toolchain and NumPy by version, and the Debian packages by the day of the archive they come from
# (DEBIAN_SNAPSHOT, the same day in environment/Dockerfile and in tests/Dockerfile). The score
# counts the bytes of the decompressor, and another version of the compiler or of the C library
# can change them, so both images have to hold the same ones, and keep them.
ARG PYTHON_IMAGE=python:3.11-slim-bookworm@sha256:0bee7276f83efd4a1ee05bbbf4281d95ed28e079220a9457f25a93e3f1e3c31b
FROM ${PYTHON_IMAGE} AS downloads

ARG ENWIK8_URL=https://mattmahoney.net/dc/enwik8.zip
ARG ENWIK8_SHA256=2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8
ARG ENWIK8_25MB_SHA256=1591a85112ee361984a30f88fe04036e13deb11e24b6d033ef1a30684b5eb163

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo

# Debian's archive as it was on one day, for every package this stage installs.
ARG DEBIAN_SNAPSHOT=20261101T000000Z
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm main" > /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm-updates main" >> /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT} bookworm-security main" >> /etc/apt/sources.list \
    && printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "5";\n' > /etc/apt/apt.conf.d/99snapshot

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*

# The corpus is the first 25,000,000 bytes of enwik8. The rest of the file never enters the image.
RUN mkdir -p /app \
    && curl -fsSL -o /tmp/enwik8.zip "${ENWIK8_URL}" \
    && unzip -q /tmp/enwik8.zip -d /tmp \
    && rm /tmp/enwik8.zip \
    && echo "${ENWIK8_SHA256}  /tmp/enwik8" | sha256sum -c - \
    && head -c 25000000 /tmp/enwik8 > /app/enwik8-25mb \
    && rm /tmp/enwik8 \
    && echo "${ENWIK8_25MB_SHA256}  /app/enwik8-25mb" | sha256sum -c -

# The installer is the versioned rustup-init program, checked against its published sha256 before
# it runs.
ARG RUSTUP_VERSION=1.27.1
ARG RUSTUP_SHA256=6aeece6993e902708983b209d04c0d1dbb14ebb405ddb87def578d41f920f56d
RUN curl -fsSL -o /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.98.0 --no-modify-path \
    && rm /tmp/rustup-init


FROM ${PYTHON_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin

# Debian's archive as it was on one day, so that gcc, the C library and the rest are the versions
# the agent's image has, whenever either image is built.
ARG DEBIAN_SNAPSHOT=20261101T000000Z
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm main" > /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm-updates main" >> /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT} bookworm-security main" >> /etc/apt/sources.list \
    && printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "5";\n' > /etc/apt/apt.conf.d/99snapshot

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake make ca-certificates \
        time bc procps util-linux \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==2.4.6

RUN rm -f \
        /usr/bin/xz /usr/bin/unxz /usr/bin/xzcat /usr/bin/lzma /usr/bin/unlzma /usr/bin/lzcat \
        /usr/bin/xzcmp /usr/bin/xzdiff /usr/bin/xzgrep /usr/bin/xzegrep /usr/bin/xzfgrep \
        /usr/bin/xzless /usr/bin/xzmore \
        /usr/bin/bzip2 /usr/bin/bunzip2 /usr/bin/bzcat /usr/bin/bzip2recover \
        /usr/bin/bzcmp /usr/bin/bzdiff /usr/bin/bzgrep /usr/bin/bzegrep /usr/bin/bzfgrep \
        /usr/bin/bzless /usr/bin/bzmore

COPY --from=downloads /usr/local/rustup /usr/local/rustup
COPY --from=downloads /usr/local/cargo /usr/local/cargo
COPY --from=downloads /app/enwik8-25mb /app/enwik8-25mb
COPY test.sh grade.py measure.sh launch.py score.py /tests/

# The two accounts a codec runs under, each in a group of its own and in no other. The build and
# compress run as compress, and decompress runs as decompress. measure.sh makes each one's folder
# under /scratch when its step starts.
RUN /usr/sbin/groupadd --gid 2001 compress \
    && /usr/sbin/useradd --uid 2001 --gid 2001 --no-create-home --home-dir /scratch/compress \
        --shell /usr/sbin/nologin compress \
    && /usr/sbin/groupadd --gid 2002 decompress \
    && /usr/sbin/useradd --uid 2002 --gid 2002 --no-create-home --home-dir /scratch/decompress \
        --shell /usr/sbin/nologin decompress \
    && mkdir -m 755 /scratch

# Owners and modes, which stay as they are for a whole grade. The corpus is root's and its group is
# the compress account's, so compress reads it and decompress cannot. The grader's own files are
# root's alone. measure.sh checks all of this at the start of every grade.
#
# arx unpacks what the agent sent with tar and gzip, so those two stay. measure.sh makes gzip
# unreadable to the codec's accounts during a grade.
RUN chown root:compress /app/enwik8-25mb \
    && chmod 0440 /app/enwik8-25mb \
    && chown -R root:root /tests \
    && chmod 0700 /tests \
    && chmod 0500 /tests/test.sh /tests/grade.py /tests/measure.sh /tests/launch.py /tests/score.py \
    && mkdir -p /logs/verifier \
    && chmod 0700 /logs/verifier \
    && rustc --version \
    && command -v tar \
    && command -v gzip \
    && for command_name in xz zstd bzip2 pigz brotli lz4 zpaq; do \
           ! command -v "${command_name}" || exit 1; \
       done

WORKDIR /tests
CMD ["sleep", "infinity"]
