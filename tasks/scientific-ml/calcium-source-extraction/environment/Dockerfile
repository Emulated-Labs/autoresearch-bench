# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     metric.py                    given: the grader's metric and checks
#     data/                        given
#       README.md                  the dataset
#       train/                     a second movie with its true cells: video.tif, acquisition.txt
#         ground_truth/            and the true cells, in the format the grader's are in
#       test/                      the graded movie, without its true cells: video.tif, acquisition.txt
#     results/                     what `submit` sends, empty at the start
#       predictions.npz            what is graded, once the agent writes it
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.11 with numpy, scipy, the usual imaging packages and torch (the CPU
# build, since the task has no GPU), and git. The two movies come from a pinned revision of a
# Hugging Face dataset. The true cells of the graded movie are not in this image.
FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends git procps libglib2.0-0 libgl1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.4.1" \
    && pip install --no-cache-dir \
        "numpy==1.26.4" \
        "scipy==1.13.1" \
        "pandas==2.2.3" \
        "numba==0.60.0" \
        "tifffile==2024.9.20" \
        "imageio==2.36.0" \
        "imageio-ffmpeg==0.5.1" \
        "h5py==3.12.1" \
        "opencv-python-headless==4.10.0.84" \
        "scikit-image==0.24.0" \
        "scikit-learn==1.5.2" \
        "matplotlib==3.9.2" \
    && python3 -c "import torch, numpy, scipy, pandas, numba, tifffile, imageio, h5py, cv2, skimage, sklearn" \
    && python3 -c "assert __import__('torch').version.cuda is None, 'torch must be the CPU build'"

# arx's own commands (submit, clock) run in this container and need these.
RUN for tool in python3 tar setpriv flock pkill timeout; do \
        command -v "$tool" > /dev/null || { echo "missing $tool" >&2; exit 1; }; \
    done

# The two movies, from a pinned revision of the dataset, checked by file count, bytes and a hash of
# the file names and sizes. The dataset calls the graded movie "heldout": here it is data/test.
# The downloader is pinned: a later one reads responses through a decoder that the base image's
# brotli does not support, and the download fails. The bytes are summed in Python, which prints a
# total of any size as a whole number for the check to compare.
ARG HF_REPO=Emulated-Inc/calcium-source-extraction
ARG HF_REVISION=e62e85f60fc1e5613e199c18ee230f8510ba3809
ARG EXPECT_FILES=8
ARG EXPECT_BYTES=477538129
ARG EXPECT_TREE=ef16a6ff21aba35b40826c7dce741296f2deb0a635bd8f89a549c9ca96567a43
RUN pip install --no-cache-dir "huggingface_hub[hf_xet]==0.36.2" \
    && python3 -c "__import__('huggingface_hub').snapshot_download('$HF_REPO', repo_type='dataset', revision='$HF_REVISION', local_dir='/tmp/download', allow_patterns=['data/heldout/*', 'data/train/*'])" \
    && cd /tmp/download/data \
    && files="$(find heldout train -type f | wc -l)" \
    && bytes="$(find heldout train -type f -printf '%s\n' | python3 -c 'import sys; print(sum(map(int, sys.stdin)))')" \
    && tree="$(find heldout train -type f -printf '%p\t%s\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)" \
    && echo "movies: $files files, $bytes bytes, tree $tree" \
    && test "$files" -eq "$EXPECT_FILES" \
    && test "$bytes" -eq "$EXPECT_BYTES" \
    && test "$tree" = "$EXPECT_TREE" \
    && mkdir -p /app/data \
    && mv /tmp/download/data/train /app/data/train \
    && mv /tmp/download/data/heldout /app/data/test \
    && cd / \
    && rm -rf /tmp/download \
    && pip uninstall -y -q huggingface_hub hf_xet \
    && ! pip show -q huggingface_hub 2> /dev/null

# The video settings metric.py reads beside a ground truth (the same file as the grader's), so the
# second movie's true cells score predictions the way the grader's do.
COPY data/train/ground_truth/config.json /app/data/train/ground_truth/config.json
COPY metric.py /app/
COPY data/README.md /app/data/README.md

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
RUN useradd --create-home --shell /bin/bash agent \
    && chmod -R a-w /app \
    && chmod 1777 /app \
    && mkdir /app/results \
    && chown agent:agent /app/results \
    && python3 -c "import sys; sys.path.insert(0, '/app'); import metric"

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
