# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     data/                        given
#       README.md                  the files, the frame format and the tracking columns
#       pair.json                  days between the recordings, plane depths, box sizes, frame counts
#       day_a/frames.tif           day A, every frame
#       day_a/tracking.csv         day A's positions, one row per frame
#       day_b_calibration/frames.tif   day B's first minutes, with no tracking
#     stream_frames.py             given: the grader's real-time streamer, to run on the agent's own decoder
#     stream.sh                    given: the grader's sandbox around it, to read (it needs root)
#     grade.py                     given: the grader's rules and scores, to read
#     solution/                    the decoder, which is what `submit` sends; empty at the start
#       run.sh                     the decoder's entry point, once the agent writes it
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: numpy, scipy, scikit-learn, scikit-image, OpenCV, pandas, tifffile, h5py,
# matplotlib and torch (the CPU build), and git. A grade runs the decoder on the same packages
# (tests/Dockerfile pins the same versions). The rest of day B and its positions are not in this
# image.
FROM python:3.12-slim@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        numpy==2.5.3 \
        scipy==1.18.1 \
        scikit-learn==1.9.1 \
        scikit-image==0.26.0 \
        opencv-python-headless==5.0.0.93 \
        pandas==3.0.6 \
        tifffile==2026.9.15 \
        h5py==3.16.0 \
        matplotlib==3.11.2 \
        packaging==26.3 \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.0

# The agent's half of one pair of recordings, from a pinned revision of the dataset, each file
# checked against its SHA-256. Downloaded, checked and made read-only in one step, so the 4 GB is
# stored once.
ARG DATASET=https://huggingface.co/datasets/RyanIRL/ca1-cross-day-decoding/resolve/110f199f8ba0186d517eb76cee10b4859f085649/20210316_to_20210322/agent
RUN mkdir -p /app/data/day_a /app/data/day_b_calibration \
    && cd /app/data \
    && for file in pair.json day_a/frames.tif day_a/tracking.csv day_b_calibration/frames.tif; do \
        curl -fsSL --http1.1 --retry 10 --retry-all-errors --retry-delay 15 -C - \
            -o "$file" "$DATASET/$file" || exit 1; \
    done \
    && echo "ff65168ebb29ba1dbf5a59426011839da3d4d2c4368d8122666a232e9dc42263  day_a/frames.tif" | sha256sum -c - \
    && echo "32eec01f2e3d070f28e6d8bc2934998753971a53c1b6a9758b8b67161338bade  day_a/tracking.csv" | sha256sum -c - \
    && echo "0e0e2d1afb6b2e5b731a0fa21d683f3f17cc6b3ec7c1bb8648ab14cebbc44a0d  day_b_calibration/frames.tif" | sha256sum -c - \
    && echo "0511714b970d9c4e8f51f2d613380ee2a31fc81a1ff966a1a699dbb7641efe46  pair.json" | sha256sum -c - \
    && chmod -R a-w /app/data

# The description of the data, and the grader's own files, the same as in tests/, with none of its
# data.
COPY data/README.md /app/data/README.md
COPY grade.py stream.sh stream_frames.py /app/
RUN chmod a-w /app/data/README.md /app/grade.py \
        /app/stream.sh /app/stream_frames.py

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
RUN useradd --create-home --uid 1000 agent \
    && mkdir -p /app/solution \
    && chown agent:agent /app/solution \
    && chmod 1777 /app \
    && git config --system user.email "agent@task.local" \
    && git config --system user.name "agent" \
    && git config --system init.defaultBranch main

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
