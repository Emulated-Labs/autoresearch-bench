# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     metric.py                    given: the grader's metric and checks
#     data/                        given
#       README.md                  the data dictionary
#       train/                     training images and their labels
#       test/                      test images, without labels
#       sample_predictions.csv     a predictions file in the right format
#     results/                     what `submit` sends, empty at the start
#       predictions.csv            what is graded, once the agent writes it
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: torch with CUDA, numpy, scipy, opencv, scikit-image and pandas, and git. The
# test images' labels are not in this image.
ARG BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git less procps zip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 opencv-python-headless==4.10.0.84 \
      scikit-image==0.24.0 pandas==2.2.3

# python3, python, pip and pip3 are the image's in any shell, also one that starts without its PATH.
RUN for name in python3 python pip pip3; do ln -sf "/opt/conda/bin/$name" "/usr/local/bin/$name"; done

COPY data/ /app/data/
COPY metric.py /app/metric.py

# The base image's own account, if it has one, holds uid 1000, which the agent gets. /app is open to
# the agent the way /tmp is: it can make anything there, and cannot remove or rename what it was
# given.
RUN (userdel -r ubuntu 2>/dev/null || true) && useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod -R a-w /app/data /app/metric.py \
    && chmod 1777 /app \
    && mkdir /app/results \
    && chown agent:agent /app/results \
    && python3 -c "import numpy, scipy, skimage, cv2, pandas, PIL, torch, torchvision"

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
