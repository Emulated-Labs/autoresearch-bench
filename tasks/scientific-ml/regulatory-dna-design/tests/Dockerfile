# The grading container
#
#   /tests/                    this folder
#     test.sh, grade.py        the grade: the trusted half, which holds the held-out models
#     run_design.py            the untrusted half: runs the agent's design() as the user nobody
#     score.py                 the grade's constants and arithmetic (the agent has the same file)
#     oracle_client.py         the oracle object a grade hands design(): a client of the service
#     oracle_server.py         the oracle service: the activity model in a process of its own,
#     oracle.py, oracle.pth    the model and its weights, both root's alone
#     held_out/                readable by root only: the three held-out models, their z scale, the
#                              pool the starting sequences are drawn from, and held_out_models.py,
#                              which scores with them
#     check_image.py           run once at build: who can read what in here
#   /app/solution/             what the agent sent, unpacked where the agent had it: the varseq tree
#     varseq/design_task.py    design(), the function that is graded
#   /opt/venv/                 numpy and torch, the same versions as in the agent's image
#   /logs/verifier/            where grade.py writes reward.json, report.txt and report.json
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                      the agent's working directory: check.py, grade.py, run_design.py,
#                              score.py, oracle_client.py, and solution/ (the varseq tree, a git
#                              repository), which is what is sent
#
# The grading image: the same Amazon Linux 2023 base and the same numpy and torch as the agent's
# image (keep the two in step). A grade imports json, os, numpy and torch and nothing else, so
# nothing else is installed. It serves the activity model from oracle.pth over a unix socket, the
# way the agent's image serves it, and never from inside the process that runs design(). CPU only
# and x86_64 only, because the torch CPU index publishes no arm wheel for 2.8.0+cpu.
FROM amazonlinux:2023

# tsflags=nocaps: a gVisor builder cannot cap_set_file on the shadow-utils unpack.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False --allowerasing \
      curl \
      git tar gzip unzip rsync patch procps-ng ca-certificates \
      which \
      python3.11 python3.11-pip python3.11-devel \
      python3.12 python3.12-pip python3.12-devel \
      gcc gcc-c++ make \
      zlib-devel bzip2-devel xz-devel \
    && dnf clean all \
    && rm -rf /var/cache/dnf

RUN python3.11 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --quiet --upgrade pip==26.3 \
    && /opt/venv/bin/python -m pip install --quiet \
         --extra-index-url https://download.pytorch.org/whl/cpu \
         numpy==2.0.2 torch==2.8.0+cpu filelock==4.3.0

# arx unpacks what the agent sent and starts the grade with python3 and python.
RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python3 && python3 --version \
    && (command -v python > /dev/null || ln -s /usr/local/bin/python3 /usr/local/bin/python)

COPY test.sh grade.py run_design.py score.py oracle_client.py oracle_server.py oracle.py \
     oracle.pth check_image.py /tests/
COPY held_out/ /tests/held_out/

# Who can read what. The user that runs design() gets the code it runs and the client it reaches
# the oracle service with. The activity model, the service that serves it and the held-out models
# are root's alone, so that user can neither score a sequence without being counted nor see what
# its designs are scored against. check_image.py fails the build if that is not so.
RUN chown -R root:root /tests \
    && chmod 0755 /tests /tests/test.sh \
    && chmod 0444 /tests/grade.py /tests/run_design.py /tests/score.py /tests/oracle_client.py \
                  /tests/check_image.py \
    && chmod 0400 /tests/oracle.py /tests/oracle_server.py /tests/oracle.pth \
    && chmod 0700 /tests/held_out \
    && mkdir -p /logs/verifier /app/solution \
    && /opt/venv/bin/python -c "import numpy, torch; print('venv ok', torch.__version__, numpy.__version__)" \
    && /opt/venv/bin/python -c "import torch; weights = torch.load('/tests/oracle.pth', map_location='cpu'); print('oracle weights ok', len(weights))" \
    && python3 /tests/check_image.py

ENV LOG_DIR=/logs/verifier PYTHONDONTWRITEBYTECODE=1
WORKDIR /tests
CMD ["sleep", "infinity"]
