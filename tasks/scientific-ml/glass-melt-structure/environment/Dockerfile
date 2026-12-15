# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     metric.py                    given: the grader's metric and checks
#     data/                        given
#       README.md                  the materials, the files and the conventions
#       materials.json             every material's composition, density, temperature and what is
#                                  predicted for it, with scattering lengths and form factors
#       xray/<material>.csv        the measured X-ray S(k) given for 23 of the 31 materials
#       sample_predictions.csv     a predictions file in the right format, S(k) = 1 everywhere
#     results/                     what `submit` sends, empty at the start
#       predictions.csv            what is graded, once the agent writes it
#   /opt/models/                   MACE-MP-0 small and medium, interatomic potentials for MACE
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Python 3.12 with torch (CUDA), MACE, ASE, LAMMPS (with OpenMP), OpenMM (with
# CUDA), numpy, scipy, numba, pandas and matplotlib, and git. The held-out measurements are not in
# this image.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ca-certificates curl git less procps \
    && rm -rf /var/lib/apt/lists/*

# torch from PyPI is the CUDA 12 build. The mpich wheel puts libmpi in /usr/local/lib, which the
# LAMMPS wheel loads, so ldconfig runs after the install.
RUN pip install --no-cache-dir \
        "torch==2.6.0" \
        "numpy==2.5.4" \
        "scipy==1.18.1" \
        "numba==0.68.1" \
        "pandas==3.1.1" \
        "matplotlib==3.11.2" \
        "filelock==4.3.0" \
        "packaging==26.3" \
        "ase==3.29.0" \
        "mace-torch==0.3.17" \
        "lammps==2025.7.22.4.0" \
        "mpich==5.0.2" \
        "openmm==8.6.1" \
        "openmm-cuda-12==8.6.1" \
    && ldconfig \
    && python3 -c "import torch, numpy, scipy, numba, pandas, matplotlib, ase, mace, openmm; assert torch.version.cuda" \
    && python3 -c "import lammps; L = lammps.lammps(cmdargs=['-log', 'none', '-screen', 'none']); assert L.has_style('pair', 'pedone') and L.has_style('kspace', 'pppm'); print(L.version())"

# arx's own commands (submit, clock) run in this container and need these.
RUN for tool in python3 tar setpriv flock pkill timeout; do \
        command -v "$tool" > /dev/null || { echo "missing $tool" >&2; exit 1; }; \
    done

# MACE-MP-0 small and medium, from the release of the mace-mp repository, and its MIT licence,
# checked by their sha256.
RUN mkdir -p /opt/models \
    && curl -fsSL -o /opt/models/mace-mp-0-small.model \
        https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model \
    && curl -fsSL -o /opt/models/mace-mp-0-medium.model \
        https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model \
    && curl -fsSL -o /opt/models/LICENSE https://raw.githubusercontent.com/ACEsuit/mace-mp/16a9f178706ce053f3ca8531efbab00a305d0854/LICENSE \
    && printf '%s\n' \
        "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  /opt/models/mace-mp-0-small.model" \
        "01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845  /opt/models/mace-mp-0-medium.model" \
        "31ea0ccf7bc19797081bff51c7eff3a3927c8cb6c1d7a726dec3d157b436da1c  /opt/models/LICENSE" \
        | sha256sum -c - \
    && chmod -R a-w /opt/models

COPY metric.py /app/
COPY data/ /app/data/

# /app is open to the agent the way /tmp is: it can make anything there, and cannot remove or
# rename what it was given.
RUN useradd --create-home --shell /bin/bash --uid 1000 agent \
    && chmod -R a-w /app \
    && chmod 1777 /app \
    && mkdir /app/results \
    && chown agent:agent /app/results \
    && python3 /app/metric.py /app/data/sample_predictions.csv

WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
