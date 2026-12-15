# The agent's container
#
#   /app/                      the agent's working directory (it starts here)
#     cherimoya/               the cherimoya package, a git repository, which is what `submit` sends
#       cherimoya/cheri.py     the Cheri block, the only file a grade reads
#     benchmark/               the grader's measuring code (read-only)
#       measure.py             what a grade runs: checks every step, times the steps, gives the score
#       worker.py              the process a block runs in while measure.py measures it
#       original_cheri.py      the block as it started (plain PyTorch), to measure against
#   /opt/venv/                 torch and triton: run GPU code with /opt/venv/bin/python
#
# benchmark/ is root's and read-only. cherimoya/ is the agent's own, and so is anything else it
# makes in /app.
#
# The agent's image: the same base, toolchain and Python packages as the grading image (keep the
# two in step). Our reference Triton implementation is not in this image.
#
# The base image is one dated release of Amazon Linux 2023, and dnf in it reads that release's
# repository alone, so the tag also fixes the version of every dnf package.
FROM amazonlinux:2023.12.20261102.0

# The NVIDIA runtime injects /dev/nvidia* only when NVIDIA_VISIBLE_DEVICES is in the container's
# configuration, and this base image sets neither variable. Without them the container sees no GPU.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# gcc and make: Triton compiles a small C launcher at first use. util-linux: arx's own commands
# need setpriv and flock. tsflags=nocaps: an image builder without file capabilities cannot unpack
# shadow-utils otherwise.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False --allowerasing \
      curl \
      util-linux gawk sed \
      git tar gzip unzip rsync patch procps-ng openssh-clients ca-certificates \
      which less vim-minimal \
      python3.11 python3.11-pip python3.11-devel \
      python3.12 python3.12-pip python3.12-devel \
      gcc gcc-c++ make \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Triton compiles its launcher against the headers of the python the venv was made from. Without
# python3-devel: `fatal error: Python.h: No such file or directory`.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False python3-devel \
    && dnf clean all && rm -rf /var/cache/dnf

# Every package the venv holds, at one version (pip and setuptools come with the base image's
# python3), the same as a grade uses. Owned by root: the agent can run it and cannot change it.
# There is no PyPI while the agent works, so this is the only torch and triton it has.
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

# python3 is 3.11 for arx's own commands, without touching the system python3 the venv was made
# from (/usr/local/bin comes before /usr/bin on PATH).
RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python3 && python3 --version

COPY benchmark/ /app/benchmark/
COPY cherimoya/ /app/cherimoya/

# original_cheri.py is the block as the repository starts with it, copied before the agent can
# change it. /app is open to the agent the way /tmp is: it can make anything there, and cannot
# remove or rename what is root's.
RUN useradd --create-home --shell /bin/bash --uid 1000 agent \
    && cp /app/cherimoya/cherimoya/cheri.py /app/benchmark/original_cheri.py \
    && git config --system user.email "agent@localhost" \
    && git config --system user.name "agent" \
    && git config --system init.defaultBranch main \
    && git config --system --add safe.directory /app/cherimoya \
    && cd /app/cherimoya \
    && printf '\n# scratch files\nresults.tsv\nrun.log\n*.log\n' >> .gitignore \
    && git init -q && git add -A && git commit -qm "cherimoya, with the Cheri block in plain PyTorch" \
    && chown -R agent:agent /app/cherimoya \
    && chmod -R a+rX /app/benchmark \
    && chmod -R a-w /app/benchmark \
    && chmod 1777 /app

# A shell started without the image's PATH (`su agent -c`) still finds git and python3.
RUN printf 'export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n' > /etc/profile.d/path.sh
ENV BASH_ENV=/etc/profile.d/path.sh

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
