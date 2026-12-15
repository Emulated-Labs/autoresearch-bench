# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     metric.py                    given: the grader's metric and checks
#     data/                        given
#       README.md                  the records, the page layout, the images and the predictions format
#       train.csv                  the training records
#       train/<id>/                each one's signals (<id>.csv) and nine images of its printed page
#       test.csv                   the test records, and the rows each lead must have
#       test/<id>.jpg              one image of each test record's printed page
#       sample_predictions.csv     a predictions file in the right format, all zeros
#     results/                     what `submit` sends, empty at the start
#       predictions.csv            what is graded, once the agent writes it
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: torch with CUDA, torchvision, numpy, scipy, pandas, pillow, opencv,
# scikit-image and pyarrow, and git. The dataset comes from a pinned revision of a Hugging Face
# dataset. The test records' signals are not in this image.
ARG BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git less procps zip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 pillow==10.4.0 \
      opencv-python-headless==4.10.0.84 scikit-image==0.24.0 pyarrow==17.0.0 torchvision==0.19.1

# python3, python, pip and pip3 are the image's in any shell, also one that starts without its PATH.
RUN for name in python3 python pip pip3; do ln -sf "/opt/conda/bin/$name" "/usr/local/bin/$name"; done

# The dataset, from a pinned revision, checked by file count, bytes and a hash of the file names
# and sizes. It is 12.8 GB, so it is moved into place in this same step: a later step that touched
# the files would store them in the image a second time. The dataset's sample_submission.csv is
# named for what the file is called here, and its own README.md is replaced by ours below, which
# uses this container's paths and names. download_data.py asks for the files one by one and waits
# whenever the hub's request limit is reached, so the build needs no token. The downloader is
# pinned: a later one reads responses through a decoder that the base image's brotli does not
# support. The bytes are summed in Python, since this image's awk prints a sum this large in
# exponent form, which the comparison below cannot read.
ARG HF_REPO=Emulated-Inc/ecgdig
ARG HF_REVISION=0cd3fae296ffa7b3c2657a033bbea1910ea52581
ARG EXPECT_FILES=7074
ARG EXPECT_BYTES=12821532396
ARG EXPECT_TREE=b476fd2dcfec31e3b18025da79d38d723cb1efd19e4ea99594d8c290b61a665b
COPY download_data.py /tmp/download_data.py
RUN pip install --no-cache-dir huggingface_hub==0.36.2 \
    && HF_HUB_DISABLE_XET=1 python3 /tmp/download_data.py "$HF_REPO" "$HF_REVISION" /tmp/download \
    && cd /tmp/download/data \
    && files="$(find . -type f | wc -l)" \
    && bytes="$(find . -type f -printf '%s\n' | python3 -c 'import sys; print(sum(map(int, sys.stdin)))')" \
    && tree="$(find . -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)" \
    && echo "dataset: $files files, $bytes bytes, tree $tree" \
    && test "$files" -eq "$EXPECT_FILES" \
    && test "$bytes" -eq "$EXPECT_BYTES" \
    && test "$tree" = "$EXPECT_TREE" \
    && mkdir -p /app \
    && mv /tmp/download/data /app/data \
    && mv /app/data/sample_submission.csv /app/data/sample_predictions.csv \
    && rm /app/data/README.md \
    && rm -rf /tmp/download /tmp/download_data.py \
    && (pip uninstall -y huggingface_hub hf_xet > /dev/null 2>&1 || true)

COPY metric.py /app/
COPY data/README.md /app/data/README.md

# The base image's own account, if it has one, holds uid 1000, which the agent gets. /app is open to
# the agent the way /tmp is: it can make anything there, and cannot remove or rename what it was
# given.
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod 1777 /app \
    && mkdir /app/results \
    && chown agent:agent /app/results \
    && python3 /app/metric.py /app/data/sample_predictions.csv /app/data/test.csv

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
