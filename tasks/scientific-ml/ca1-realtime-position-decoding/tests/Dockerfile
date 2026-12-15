# The grading container
#
#   /tests/                        this folder, readable by root only
#     test.sh, grade.py            the grade: the rules and the scores
#     stream.sh                    runs the decoder as a user of its own, with no way to read /tests
#     stream_frames.py             sends it day B's frames on the acquisition clock, collects its answers
#     data/                        downloaded at build, never given to the agent
#       day_b_stream/frames.tif    day B after the calibration block
#       day_b_stream/tracking.csv  the true positions for those frames
#       split.json                 where the dev stretch ends and the test stretch begins
#   /app/solution/                 what the agent sent, unpacked where the agent had it
#     run.sh                       the decoder's entry point
#   /logs/verifier/                where grade.py writes reward.json, report.txt and report.json,
#                                  and stream.sh the decoder's answers and its log
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                          the agent's working directory: data/ (day A, day B's calibration
#                                  frames), grade.py, stream.sh, stream_frames.py, and solution/
#                                  (the decoder), which is what is sent
#
# The grading image has the same Python packages as the agent's image, because a grade runs the
# submitted decoder here.
FROM python:3.12-slim@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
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

# The grader's half of the same pair of recordings as the agent's image, from a pinned revision of
# the dataset, each file checked against its SHA-256. It is root-only from this step on, and it
# comes before the scripts so that editing a script keeps this layer.
ARG DATASET=https://huggingface.co/datasets/RyanIRL/ca1-cross-day-decoding/resolve/110f199f8ba0186d517eb76cee10b4859f085649/20210316_to_20210322/judge
RUN mkdir -p /tests/data/day_b_stream \
    && cd /tests/data \
    && for file in day_b_stream/frames.tif day_b_stream/tracking.csv split.json; do \
        curl -fsSL --http1.1 --retry 10 --retry-all-errors --retry-delay 15 -C - \
            -o "$file" "$DATASET/$file" || exit 1; \
    done \
    && echo "69ad746c25761f940688c88500769597899c0ae0da43c5b7dd6f465c42ed2473  day_b_stream/frames.tif" | sha256sum -c - \
    && echo "14b2eab4a6e50b15ed74dbc8b8caec131f619df8edf4a153a027d22e0eb21701  day_b_stream/tracking.csv" | sha256sum -c - \
    && echo "124044b859a9085313234bcd083dfdca94ee460b50e6c66913825e31f241876b  split.json" | sha256sum -c - \
    && chmod -R go-rwx /tests

# The grader's files are root-only like the data, so the decoder's user cannot list /tests. Only
# the new files are changed, so the data's layer is not stored a second time.
COPY test.sh grade.py stream.sh stream_frames.py /tests/
RUN chmod 0700 /tests/test.sh /tests/grade.py /tests/stream.sh /tests/stream_frames.py \
    && mkdir -p /logs/verifier /app/solution

WORKDIR /tests
CMD ["sleep", "infinity"]
