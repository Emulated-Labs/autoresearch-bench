# The agent container (Cloud TPU v6e-4; at run time the host runtime injects /dev/vfio/*,
# unlimited memlock, nofile 100000, SYS_NICE, TPU_* topology/metrics variables, and the vBar Unix
# socket into the container).
#
#   /app/                           working directory where the agent starts
#     metric.py                     submission validator and annulus R^2 metric
#     simulator.py                  reference NumPy/SciPy NFW strong-lensing simulator
#     data/
#       README.md                   data dictionary
#       train_sources.npy           33,000 cleaned 64x64 HST COSMOS background source stamps
#       train_foregrounds.npy       14,923 cleaned 64x64 HST COSMOS foreground galaxy stamps
#       test_images.npy             1,600 held-out 128x128 float32 lensed images (no labels)
#       sample_kappa.npy            prior-mean annulus map matching required submission format
#     results/                      what `submit` sends, empty at the start
#       kappa.npy                   float array of shape (1600, 128, 128)
#   /opt/                           three peer TPU environments (none placed on PATH)
#     venv-jax/                     JAX 0.12.1 (+ Flax, Optax, Equinox) and CPU-only PyTorch 2.15
#     venv-torchtpu/                PyTorch 2.15 + TorchTPU 0.3.0 (+ JAX 0.12.1, Flax, Optax, Equinox)
#     venv-torch-xla/               PyTorch 2.9 + PyTorch/XLA 2.9.0 (+ bundled torchax, Flax, Optax,
#                                   Equinox, and pinned JAX 0.7.1)
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# build-essential supplies g++ (including for CPU torch.compile with inductor); pigz accelerates
# COSMOS archive extraction during image build.
RUN DEBIAN_FRONTEND=noninteractive apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        build-essential ca-certificates curl git less procps libtcmalloc-minimal4 util-linux pigz \
    && rm -rf /var/lib/apt/lists/* \
    && test -e /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4

# Preload tcmalloc so host memory used as libtpu compilation scratch (tens of GiB per function) is
# returned to the OS after free instead of being retained by glibc's allocator.
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4

# Prevent TPU frameworks from querying the unreachable instance metadata server when invoked without
# attached chips (such as during image builds); fail quickly instead of hanging. No TPU environment
# is placed on PATH, VIRTUAL_ENV is left unset, and TORCH_DEVICE_BACKEND_AUTOLOAD is left unset
# (setting it to 0 suppresses even explicit `import torch_tpu`).
ENV TPU_SKIP_MDS_QUERY=1

# System Python (/usr/local, invoked as `python3`) carries only shared CPU scientific libraries and
# no TPU framework; all three environments under /opt inherit these packages.
RUN pip install --no-cache-dir \
        "numpy==2.5.5" \
        "scipy==1.18.1" \
        "scikit-learn==1.9.1" \
        "scikit-image==0.26.0" \
        "pandas==3.1.2" \
        "matplotlib==3.11.2" \
        "h5py==3.16.0" \
        "numba==0.68.1" \
        "einops==0.8.2" \
        "tqdm==4.70.1" \
        "astropy==7.0.1" \
    && python3 -c "import numpy, scipy, sklearn, skimage, pandas, matplotlib, h5py, numba, einops, tqdm, astropy; print(numpy.__version__, scipy.__version__, astropy.__version__)" \
    && pip check

# Hidden shared base for the libtpu 0.0.53.2 / PyTorch 2.15 line. Kept as a dot-directory so
# `ls /opt` lists only the three peer environments. torch==2.15.0+cpu lives beside JAX without
# torch_tpu so /opt/venv-jax can reuse CPU PyTorch (for data loaders or checkpoints) and
# /opt/venv-torchtpu can share both torch and libtpu without duplicating them or triggering
# torch_tpu autoload on `import torch` inside /opt/venv-jax.
RUN python3 -m venv --system-site-packages /opt/.tpu-base \
    && /opt/.tpu-base/bin/pip install --no-cache-dir \
        "jax[tpu]==0.12.1" \
        "jaxlib==0.12.1" \
        "libtpu==0.0.53.2" \
        "flax==0.12.12" \
        "optax==0.2.9" \
        "equinox==0.13.8" \
        "numpy==2.5.5" \
        "scipy==1.18.1" \
    && /opt/.tpu-base/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.15.0+cpu" \
    && /opt/.tpu-base/bin/python -c "import importlib.util, jax, flax, optax, equinox, numpy, sklearn, torch; assert numpy.__file__.startswith('/usr/local/lib/'), numpy.__file__; assert torch.version.cuda is None, 'torch must be the CPU build'; assert importlib.util.find_spec('torch_tpu') is None, 'torch_tpu must not be in .tpu-base'" \
    && /opt/.tpu-base/bin/pip check

# JAX environment: inherits /opt/.tpu-base via site.addsitedir (rather than a bare path line, so
# nested .pth files inside .tpu-base execute) with no torch_tpu installed or autoloaded.
RUN python3 -m venv --system-site-packages /opt/venv-jax \
    && printf 'import site; site.addsitedir("/opt/.tpu-base/lib/python3.12/site-packages")\n' \
        > /opt/venv-jax/lib/python3.12/site-packages/tpu_base.pth \
    && /opt/venv-jax/bin/python -c "import importlib.metadata, importlib.util, jax, flax, optax, equinox, numpy, sklearn, torch; print('venv-jax', jax.__version__, flax.__version__, torch.__version__); assert numpy.__file__.startswith('/usr/local/lib/'), numpy.__file__; assert jax.__file__.startswith('/opt/.tpu-base/'), jax.__file__; assert torch.__file__.startswith('/opt/.tpu-base/'), torch.__file__; assert torch.version.cuda is None; assert importlib.util.find_spec('torch_tpu') is None; assert not any(ep.name == 'torch_tpu' for ep in importlib.metadata.entry_points(group='torch.backends'))" \
    && /opt/venv-jax/bin/pip check

# PyTorch + TorchTPU environment: inherits torch 2.15, libtpu 0.0.53.2, and JAX 0.12.1 via
# tpu_base.pth and adds only torch_tpu and its extra dependencies. torchrun is written as a shell
# wrapper rather than a symlink because a symlink would invoke /opt/.tpu-base/bin/python3 from its
# shebang, bypassing tpu_base.pth and dropping torch_tpu.
RUN python3 -m venv --system-site-packages /opt/venv-torchtpu \
    && printf 'import site; site.addsitedir("/opt/.tpu-base/lib/python3.12/site-packages")\n' \
        > /opt/venv-torchtpu/lib/python3.12/site-packages/tpu_base.pth \
    && /opt/venv-torchtpu/bin/pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch_tpu==0.3.0" \
        "torch==2.15.0+cpu" \
        "libtpu==0.0.53.2" \
        "numpy==2.5.5" \
    && printf '#!/bin/sh\nexec /opt/venv-torchtpu/bin/python -m torch.distributed.run "$@"\n' \
        > /opt/venv-torchtpu/bin/torchrun \
    && chmod 755 /opt/venv-torchtpu/bin/torchrun \
    && /opt/venv-torchtpu/bin/python -c "import importlib.metadata, jax, numpy, sklearn, torch, torch_tpu; print('venv-torchtpu', torch.__version__, 'jax', jax.__version__); assert numpy.__file__.startswith('/usr/local/lib/'), numpy.__file__; assert torch.__file__.startswith('/opt/.tpu-base/'), torch.__file__; assert jax.__file__.startswith('/opt/.tpu-base/'), jax.__file__; assert torch_tpu.__file__.startswith('/opt/venv-torchtpu/'), torch_tpu.__file__; assert torch.version.cuda is None; assert any(ep.name == 'torch_tpu' for ep in importlib.metadata.entry_points(group='torch.backends'))" \
    && /opt/venv-torchtpu/bin/pip check

# PyTorch/XLA environment: kept separate because torch_xla 2.9.0 requires torch 2.9.0, jax 0.7.1,
# and libtpu 0.0.21. Uses the torchax package bundled inside the torch_xla wheel rather than
# installing a separate torchax release on top of it.
RUN python3 -m venv --system-site-packages /opt/venv-torch-xla \
    && /opt/venv-torch-xla/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==2.9.0+cpu" \
        "torch_xla[tpu,pallas]==2.9.0" \
        "flax==0.12.0" \
        "equinox==0.13.0" \
        "numpy==2.5.5" \
        "scipy==1.18.1" \
    && env PJRT_DEVICE=CPU TPU_ACCELERATOR_TYPE=v6e-4 TPU_WORKER_ID=0 \
        /opt/venv-torch-xla/bin/python -c "import importlib.util, equinox, flax, jax, numpy, sklearn, torch, torch_xla, torchax; assert torch.__version__ == '2.9.0+cpu', torch.__version__; print('venv-torch-xla', torch_xla.__version__, 'jax', jax.__version__, 'equinox', equinox.__version__); assert numpy.__file__.startswith('/usr/local/lib/'), numpy.__file__; assert importlib.util.find_spec('torch_tpu') is None" \
    && /opt/venv-torch-xla/bin/pip check
ENV PJRT_DEVICE=TPU

RUN for tool in python3 tar setpriv flock pkill timeout runuser; do \
        command -v "$tool" > /dev/null || { echo "missing $tool" >&2; exit 1; }; \
    done

COPY metric.py simulator.py prepare.py /app/
COPY data/README.md /app/data/README.md
RUN cd /app \
    && python3 prepare.py agent --out /app/data \
    && rm -f /app/prepare.py \
    && python3 /app/metric.py /app/data/sample_kappa.npy \
    && chmod -R a-w /app/data /app/metric.py /app/simulator.py

# /opt/.tpu-base and /opt/venv-* stay root-owned and world-readable/executable: offline runs cannot
# install packages into them, and a `chown -R` in a later layer would duplicate their bytes via
# overlayfs copy-up.
RUN useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod 1777 /app \
    && mkdir /app/results \
    && chown agent:agent /app/results

USER agent
WORKDIR /app
CMD ["sleep", "infinity"]
