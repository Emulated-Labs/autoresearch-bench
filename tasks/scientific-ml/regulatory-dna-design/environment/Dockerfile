# The agent's container
#
#   /app/                          the agent's working directory (it starts here)
#     check.py                     given: the conditions a grade checks on design(), on one graded call
#                                  of the four, without the held-out activity and without the one
#                                  condition on what a step leaves behind
#     grade.py, run_design.py      given: the grade's own code, to read: the trusted and the untrusted half
#     score.py                     given: the grade's constants and arithmetic
#     oracle_client.py             given: the oracle object a grade hands design()
#     solution/                    the varseq library, which is what `submit` sends: a git repository
#       varseq/design_task.py      design(), the function that is graded, which starts as a stub
#       varseq/oracle.py           the agent's access to the activity model while it develops
#       varseq/_assets/            2,048 natural regulatory sequences
#   /opt/venv/                     numpy, torch and pytest: what python3 runs
#   /opt/seqdesign/                root only: the activity model's weights, the scoring service
#                                  that answers varseq/oracle.py, and its count of queries
#   /usr/local/bin/seqdesign-ensure   setuid root: starts the scoring service, and nothing else
#
# What is given is root's and read-only. Everything else in /app is the agent's own.
#
# The agent's image: Amazon Linux 2023 with the same numpy and torch as the grading image (keep the
# two in step), so an import that works here works in a grade. The held-out models are not in this
# image, and the build fails if any of their files is found in it. The activity model the task
# gives the agent is a different file, and the agent reaches it only through the scoring service,
# which counts every sequence it scores.
#
# CPU only and x86_64 only, because the torch CPU index publishes no arm wheel for 2.8.0+cpu.
FROM amazonlinux:2023

# The grading image's packages, plus an editor, ssh clients, findutils for the scan below, and
# util-linux for the setpriv and flock arx uses.
# tsflags=nocaps: a gVisor builder cannot cap_set_file on the shadow-utils unpack.
RUN dnf install -y --setopt=tsflags=nocaps --setopt=install_weak_deps=False --allowerasing \
      curl \
      util-linux gawk sed \
      git tar gzip unzip rsync patch procps-ng openssh-clients ca-certificates \
      which less vim-minimal findutils \
      python3.11 python3.11-pip python3.11-devel \
      python3.12 python3.12-pip python3.12-devel \
      gcc gcc-c++ make \
      zlib-devel bzip2-devel xz-devel \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# The venv is owned by root: the agent can use it and cannot change it. There is no package index
# while the agent works, so this is all the Python there is. varseq is not installed into it: a
# varseq under site-packages makes a grade invalid. PYTHONPATH below is how the tree is
# imported, which is also how a grade imports it.
# filelock and packaging are pinned so a rebuild installs the versions the task was measured with.
RUN python3.11 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --quiet --upgrade pip==26.3 \
    && /opt/venv/bin/python -m pip install --quiet \
         --extra-index-url https://download.pytorch.org/whl/cpu \
         numpy==2.0.2 torch==2.8.0+cpu pytest==8.4.2 filelock==4.3.0 packaging==26.3

# python3 and python are the venv's in any shell (wrappers, not symlinks: a symlink to a venv's
# python resolves past pyvenv.cfg).
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python3 "$@"\n' > /usr/local/bin/python3 \
    && chmod 755 /usr/local/bin/python3 \
    && ln -sf /usr/local/bin/python3 /usr/local/bin/python \
    && python3 -c "import numpy, torch"

# /app/solution is the varseq tree as the task ships it, a git repository with one commit. What
# `submit` sends is this tree as it is on disk. /app is open to the agent the way /tmp is: it can
# make anything there, and cannot remove or rename what it was given.
COPY check.py grade.py run_design.py score.py oracle_client.py /app/
COPY solution/ /app/solution/
RUN useradd --create-home --shell /bin/bash agent \
    && git config --system user.email "agent@task.local" \
    && git config --system user.name "agent" \
    && git config --system init.defaultBranch main \
    && git config --system --add safe.directory /app/solution \
    && cd /app/solution \
    && printf 'results.tsv\nrun.log\n*.log\n__pycache__/\n*.pyc\n' > .gitignore \
    && git init -q && git add -A && git commit -qm "the task as shipped" \
    && mkdir -p /logs \
    && chown -R agent:agent /app/solution \
    && chmod 777 /logs \
    && chmod a-w /app/check.py /app/grade.py /app/run_design.py /app/score.py \
                 /app/oracle_client.py \
    && chmod 1777 /app

# The agent's shell may start without the image's PATH, so every non-interactive bash gets it
# again. PYTHONPATH and the two thread limits are a grade's own settings (grade.py), so a time
# measured here is the time a grade would measure, not a faster one on four cores.
RUN printf 'export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\nexport PYTHONPATH=/app/solution\nexport OMP_NUM_THREADS=1\nexport MKL_NUM_THREADS=1\n' > /etc/profile.d/task-path.sh
ENV BASH_ENV=/etc/profile.d/task-path.sh PYTHONPATH=/app/solution \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Checks of the image. Plain shell and plain Python, because the base image has neither diffutils
# nor su, and a check that needs a missing program silently does nothing.
RUN set -eu; \
    test "$(uname -m)" = x86_64 || { echo "this image is x86_64 only (uname -m: $(uname -m))" >&2; exit 1; }; \
    for f in varseq/__init__.py varseq/design_task.py varseq/oracle.py \
             varseq/_assets/seed_sequences.npy; do \
      test -f "/app/solution/$f" || { echo "the tree is missing $f" >&2; exit 1; }; \
    done; \
    if find /app/solution -name '*.pth' -o -name '*.pt' | grep -q .; then \
      echo "model weights inside the submitted tree: the query budget would mean nothing" >&2; exit 1; \
    fi; \
    for pattern in 'evaluator*.pt' 'znorm_stats.json' 'natural_peaks.npy' 'held_out_models*'; do \
      hits="$(find / -xdev -name "$pattern" 2>/dev/null || true)"; \
      if [ -n "$hits" ]; then echo "a held-out file in the agent's image: $hits" >&2; exit 1; fi; \
    done; \
    unreadable="$(find /app/solution \( ! -user agent -o ! -perm -u=r \) 2>/dev/null || true)"; \
    if [ -n "$unreadable" ]; then echo "not owned by the agent or not readable by it: $unreadable" >&2; exit 1; fi; \
    cd /app; \
    PYTHONDONTWRITEBYTECODE=1 python3 -c "from pathlib import Path; import grade; errors = grade.unusable(Path('/app/solution')); assert not errors, errors"; \
    echo 'no held-out file here, and the tree as shipped is one a grade accepts'

# The scoring service. The activity model's weights are outside /app/solution on purpose: with
# them in the tree the agent submits, an agent could score as much as it liked here and in a grade
# alike, and neither budget would mean anything. /opt/seqdesign is root's alone (0700), so the agent can
# neither read the weights nor write the count, and the only way to score a sequence is the
# socket, which counts it. The service refuses any request that would pass the session's budget.
#
# seqdesign-ensure is setuid root and is the only way another user starts the service. It is
# needed because nothing the task controls runs as root in a live container: the ENTRYPOINT below
# runs as the agent, Harbor on Modal replaces it with its own command, and arx replaces it with
# its supervisor. Under Harbor, task.toml's healthcheck starts the service before the agent does
# anything. Under arx, varseq/oracle.py runs seqdesign-ensure on the first oracle call that finds
# nothing listening, and again after a restart of the container. ensure.c has the reasoning.
COPY seqdesign/ /opt/seqdesign/
RUN mv /opt/seqdesign/entrypoint.sh /usr/local/bin/seqdesign-entrypoint.sh \
    && chmod 755 /usr/local/bin/seqdesign-entrypoint.sh \
    && gcc -O2 -Wall -Werror -o /usr/local/bin/seqdesign-ensure /opt/seqdesign/ensure.c \
    && rm -f /opt/seqdesign/ensure.c \
    && chown root:root /usr/local/bin/seqdesign-ensure \
    && chmod 4755 /usr/local/bin/seqdesign-ensure \
    && chown -R root:root /opt/seqdesign \
    && chmod 700 /opt/seqdesign \
    && chmod 600 /opt/seqdesign/oracle.pth /opt/seqdesign/oracled.py \
    && chmod 700 /opt/seqdesign/start.sh \
    && mkdir -p /run/seqdesign && chmod 755 /run/seqdesign
ENV SEQDESIGN_PYTHON=/opt/venv/bin/python \
    SEQDESIGN_SOCKET=/run/seqdesign/oracle.sock \
    SEQDESIGN_STATE_DIR=/opt/seqdesign

# The last check: as the agent, the oracle really loads and scores, the weights and the count are
# out of the agent's reach, the service really refuses past its budget, and check.py, run with the
# service down, starts it or says plainly why it cannot. If any of that is untrue the build stops
# here.
COPY check_agent_image.py /tmp/check_agent_image.py
RUN /opt/venv/bin/python /tmp/check_agent_image.py \
    && rm -f /tmp/check_agent_image.py \
    && chown -R agent:agent /app/solution

WORKDIR /app
USER agent

ENTRYPOINT ["/usr/local/bin/seqdesign-entrypoint.sh"]
CMD ["sleep", "infinity"]
