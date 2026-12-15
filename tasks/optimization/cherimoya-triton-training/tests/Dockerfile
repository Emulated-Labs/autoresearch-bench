# The grading container
#
#   /tests/                    this folder
#     test.sh, grade.py        the grade
#     benchmark/               the measuring code (the agent has the same files in /app/benchmark)
#       measure.py             holds the seeds and the clock, checks every step, gives the score
#       worker.py              the process a block runs in while measure.py measures it
#   /app/cherimoya/            the submission, unpacked where the agent had it
#     cherimoya/cheri.py       the only file a grade reads
#   /opt/venv/                 torch and triton, which measure.py and the block run on
#   /work/                     where a grade keeps its copy of cheri.py and the block's home (root's:
#                              of /work the block's account can write its own home and nothing else)
#   /logs/verifier/            where grade.py writes reward.json, report.txt and report.json, and
#                              measure.py block.log and recomputation.log
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/cherimoya/, /app/benchmark/, /opt/venv/
#
# The grading image: the same base, toolchain and Python packages as the agent's image (keep the
# two in step), and this folder. grade.py runs on python3 (3.11). measure.py runs in /opt/venv as
# root and starts the block's process there as `nobody`. Nothing in this image is held back from
# that process: the measuring code is the agent's too.
#
# The base image is one dated release of Amazon Linux 2023, and dnf in it reads that release's
# repository alone, so the tag also fixes the version of every dnf package.
FROM amazonlinux:2023.12.20261102.0

# The NVIDIA runtime injects /dev/nvidia* only when NVIDIA_VISIBLE_DEVICES is in the container's
# configuration, and this base image sets neither variable.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# gcc and make: Triton compiles a small C launcher at first use. tsflags=nocaps: an image builder
# without file capabilities cannot unpack shadow-utils otherwise.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False --allowerasing \
      curl \
      git tar gzip unzip rsync patch procps-ng ca-certificates \
      which \
      python3.11 python3.11-pip python3.11-devel \
      python3.12 python3.12-pip python3.12-devel \
      gcc gcc-c++ make \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Triton compiles its launcher against the headers of the python the venv was made from.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False python3-devel \
    && dnf clean all && rm -rf /var/cache/dnf

# Every package the venv holds, at one version (pip and setuptools come with the base image's
# python3).
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --quiet \
      torch==2.8.0 triton==3.4.0 numpy==2.0.2 pytest==8.4.2 \
      filelock==3.19.1 fsspec==2025.10.0 Jinja2==3.1.6 MarkupSafe==3.0.4 mpmath==1.3.0 \
      networkx==3.2.1 sympy==1.14.0 typing_extensions==4.16.0 \
      importlib_metadata==8.7.1 zipp==3.23.1 \
      exceptiongroup==1.3.1 iniconfig==2.1.0 packaging==26.3 pluggy==1.6.0 Pygments==2.21.0 tomli==2.5.0 \
      nvidia-cublas-cu12==12.8.4.1 nvidia-cuda-cupti-cu12==12.8.90 nvidia-cuda-nvrtc-cu12==12.8.93 \
      nvidia-cuda-runtime-cu12==12.8.90 nvidia-cudnn-cu12==9.10.2.21 nvidia-cufft-cu12==11.3.3.83 \
      nvidia-cufile-cu12==1.13.1.3 nvidia-curand-cu12==10.3.9.90 nvidia-cusolver-cu12==11.7.3.90 \
      nvidia-cusparse-cu12==12.5.8.93 nvidia-cusparselt-cu12==0.7.1 nvidia-nccl-cu12==2.27.3 \
      nvidia-nvjitlink-cu12==12.8.93 nvidia-nvtx-cu12==12.8.90

# python3 is 3.11 for grade.py, without touching the system python3 the venv was made from
# (/usr/local/bin comes before /usr/bin on PATH).
RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python3 && python3 --version

COPY test.sh grade.py /tests/
COPY benchmark/ /tests/benchmark/
RUN chmod 755 /tests/test.sh \
    && chmod -R a+rX /tests \
    && mkdir -p /logs/verifier /app /work \
    && python3 -c "import sys; assert sys.version_info >= (3, 11), sys.version" \
    && /opt/venv/bin/python -c "import torch, triton, numpy; print(torch.__version__, triton.__version__, numpy.__version__)"

# arx grades in a Modal function, whose container runs `python`: make sure the command exists.
RUN command -v python > /dev/null || ln -s "$(command -v python3)" /usr/local/bin/python

WORKDIR /tests
CMD ["sleep", "infinity"]
