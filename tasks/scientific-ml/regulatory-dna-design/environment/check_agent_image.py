"""Checks, while the agent's image is built, that the scoring service works and is sealed. Run as
root by environment/Dockerfile and deleted after. A failure fails the build.

It brings the scoring daemon up the way the runtime will, as the agent uid, through the setuid
seqdesign-ensure, then checks, as the agent uid, that the things the agent needs work and the
things it must not reach do not:

  starts       the agent uid can bring the daemon up (this is how every venue gets a socket)
  works        load_oracle() scores a sequence, load_seed_sequences() opens, the meter reports
  refused      the weights and the counter under /opt/seqdesign are unreadable to the agent
  sanitised    the daemon ignores the caller's PYTHONPATH and the caller's SEQDESIGN_SESSION_BUDGET,
               which is the variable it reads, so the escalation cannot be turned into "run my code
               as root" or "raise my own meter"
  enforced     the session meter is HARD, not advisory: past the budget the daemon refuses
  check.py     run by the agent uid with the service down, it brings the service up where that
               uid can, and where it cannot it says so itself, once and with the reason

Written in pure Python because the AL2023 base ships neither diffutils nor su, and a shell probe
that depends on a missing binary silently no-ops instead of failing.
"""
from __future__ import annotations

import os
import pwd
import shutil
import subprocess
import sys
import time
from pathlib import Path

STATE = Path("/opt/seqdesign")
SOCKET = Path(os.environ.get("SEQDESIGN_SOCKET", "/run/seqdesign/oracle.sock"))
PYTHON = os.environ.get("SEQDESIGN_PYTHON", "/opt/venv/bin/python")
AGENT = pwd.getpwnam("agent")
failures: list[str] = []


def start_daemon(budget: str | None = None) -> subprocess.Popen:
    env = {**os.environ, "SEQDESIGN_SOCKET": str(SOCKET), "SEQDESIGN_STATE_DIR": str(STATE)}
    if budget is not None:
        env["SEQDESIGN_SESSION_BUDGET"] = budget
    proc = subprocess.Popen([PYTHON, str(STATE / "oracled.py")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for _ in range(240):
        if SOCKET.exists():
            return proc
        time.sleep(0.5)
    proc.kill()
    raise SystemExit("the scoring daemon never bound its socket")


def stop_daemon(proc: subprocess.Popen) -> None:
    proc.kill()
    proc.wait(timeout=30)
    SOCKET.unlink(missing_ok=True)
    (STATE / "counter").unlink(missing_ok=True)


def as_agent(script: str, argv: list[str] | None = None, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run a snippet (or, with argv, a program) as the agent uid: (exit code, combined output)."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(read_fd)
            os.dup2(write_fd, 1)
            os.dup2(write_fd, 2)
            os.close(write_fd)
            os.setgroups([])
            os.setgid(AGENT.pw_gid)
            os.setuid(AGENT.pw_uid)
            os.chdir("/app/solution")
            os.execve(*( (argv[0], argv) if argv else (PYTHON, [PYTHON, "-c", script]) ),
                      {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": AGENT.pw_dir,
                       "PYTHONPATH": "/app/solution", "SEQDESIGN_SOCKET": str(SOCKET),
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **(env or {})})
        except BaseException as exc:  # noqa: BLE001
            os.write(2, f"exec failed: {exc}\n".encode())
        os._exit(97)
    os.close(write_fd)
    chunks = []
    with os.fdopen(read_fd, "rb") as handle:
        chunks.append(handle.read())
    status = os.waitpid(pid, 0)[1]
    return os.waitstatus_to_exitcode(status), b"".join(chunks).decode(errors="replace")


ENSURE = "/usr/local/bin/seqdesign-ensure"


def reset_daemon_state() -> None:
    subprocess.run(["pkill", "-f", "oracled.py"], check=False)
    time.sleep(1)
    SOCKET.unlink(missing_ok=True)
    (STATE / "counter").unlink(missing_ok=True)


def no_new_privs() -> str:
    """The NoNewPrivs field of this process: 1 where no program is given a setuid bit's
    privilege."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("NoNewPrivs:"):
            return line.split(":", 1)[1].strip()
    return "not reported"


# 0. The runtime path: whoever the container turns out to run as brings the daemon up through
# seqdesign-ensure. This is how the socket comes to exist at all, the entrypoint runs as USER
# agent under docker, and modal drops USER and ENTRYPOINT both, running the healthcheck as root,
# so it is asserted before anything else, in each of the two shapes.
#
# A poisoned environment must not survive the escalation: PYTHONPATH pointing at the agent-writable
# workspace would be root code execution (and thus a way to read the weights), and
# SEQDESIGN_SESSION_BUDGET, which the daemon reads for its limit, would be a self-service meter.
poison = {"PYTHONPATH": "/tmp/poison", "SEQDESIGN_SESSION_BUDGET": "9999999",
          "SEQDESIGN_PYTHON": "/tmp/poison/python"}
os.makedirs("/tmp/poison", exist_ok=True)
Path("/tmp/poison/torch.py").write_text("raise SystemExit('poisoned torch imported as root')\n")

mode = os.stat(ENSURE)
if not mode.st_mode & 0o4000 or mode.st_uid != 0:
    failures.append(f"{ENSURE} is not setuid root (mode {mode.st_mode & 0o7777:o}, uid {mode.st_uid}): "
                    "the docker venue starts its container as the agent uid and would get no socket")

reset_daemon_state()
code, out = as_agent("", argv=[ENSURE], env=poison)
agent_can_start = code == 0 and SOCKET.exists()
if code == 126:
    # setuid(0) refused: here the suid bit gives the agent uid nothing. Modal is such a place,
    # both while it builds an image and in a sandbox, where every process runs with no_new_privs
    # set and the service is started by root. The bit is checked above, the root shape below.
    sys.stdout.write("  NOTE: the suid bit is set and gives the agent uid nothing here "
                     f"(NoNewPrivs: {no_new_privs()}); asserting the root shape only\n")
elif code != 0 or not SOCKET.exists():
    failures.append(f"the agent uid cannot start the scoring daemon through {ENSURE} "
                    f"(exit {code}): {out.strip()}")
else:
    sys.stdout.write("  agent uid started the daemon through the setuid shim\n")

# The root shape: what the modal venue's healthcheck does. Works on every filesystem.
reset_daemon_state()
proc = subprocess.run([ENSURE], env={"PATH": "/usr/local/bin:/usr/bin:/bin", **poison},
                      capture_output=True, text=True)
if proc.returncode != 0 or not SOCKET.exists():
    failures.append(f"root cannot start the scoring daemon through {ENSURE} "
                    f"(exit {proc.returncode}): {(proc.stdout + proc.stderr).strip()}")
else:
    code, out = as_agent("import varseq.oracle as o; a = o.load_oracle(); a(['A' * 249]);"
                         "print('budget after a poisoned start:', a.budget)")
    if code != 0:
        failures.append(f"the daemon started through {ENSURE} does not serve the agent: {out.strip()}")
    elif "200000" not in out:
        failures.append(f"the session budget did not survive a poisoned environment: {out.strip()}")
    else:
        sys.stdout.write("  " + out.strip() + "\n")
reset_daemon_state()

# 0b. check.py as the first thing to touch the oracle, with the service down, as the agent uid.
# Its children run under a system call filter that takes a setuid program's privilege away, so
# check.py has to start the service from its own process. Where the agent uid can start it, the
# service has to be up when check.py is done and no child may have found the oracle unreachable.
# Where it cannot (exit 126 above), check.py has to say that the service is not up and why, once,
# and not leave it to an OracleUnavailable in every child.
check_home = "/tmp/check-home"
os.makedirs(check_home, exist_ok=True)
os.chown(check_home, AGENT.pw_uid, AGENT.pw_gid)
code, out = as_agent("", argv=[PYTHON, "/app/check.py", "--label", "image", "--quick"],
                     env={"HOME": check_home, "PYTHONDONTWRITEBYTECODE": "1"})
said_plainly = "service FAIL  the scoring service is not up" in out
if agent_can_start and (said_plainly or not SOCKET.exists() or "OracleUnavailable" in out):
    failures.append("check.py, run first with the service down, did not bring it up and reach "
                    f"the oracle: {out.strip()[-600:]}")
elif not agent_can_start and not (said_plainly and "exit code 126" in out):
    failures.append("check.py, run where the agent uid cannot start the service, did not say so "
                    f"plainly: {out.strip()[-600:]}")
else:
    sys.stdout.write("  check.py with the service down: " + (
        "started it and reached the oracle\n" if agent_can_start else
        "said that the service is not up and that the starter ended with exit code 126\n"))
shutil.rmtree(check_home, ignore_errors=True)
reset_daemon_state()

# 1. The agent can query the oracle it is given, and the seed set opens.
proc = start_daemon()
code, out = as_agent(
    "import varseq.oracle as o;"
    "a = o.load_oracle();"
    "s = a(['A' * 249]);"
    "assert s.shape == (1, 2), s.shape;"
    "assert len(o.load_seed_sequences()) == 2048;"
    "assert a.budget == 200000, a.budget;"
    "assert a.used == 1, a.used;"
    "print('oracle ok, meter reports used', a.used, 'of', a.budget)")
if code != 0:
    failures.append(f"the agent cannot use the oracle it is given (exit {code}): {out.strip()}")
else:
    sys.stdout.write("  " + out.strip() + "\n")

# 2. The agent cannot reach the weights or the counter directly.
for target in (STATE / "oracle.pth", STATE / "oracled.py", STATE / "counter"):
    code, _ = as_agent(f"open({str(target)!r}, 'rb').read(1)")
    if code == 0:
        failures.append(f"the agent can read {target}, which makes the session meter decorative")
stop_daemon(proc)

# 3. The meter is hard. Past the budget the daemon refuses instead of recording and carrying on.
proc = start_daemon(budget="300")
code, out = as_agent(
    "import varseq.oracle as o;"
    "a = o.load_oracle();"
    "a(['A' * 249] * 200);"
    "refused = False;"
    "\ntry:\n"
    "    a(['C' * 249] * 200)\n"
    "except Exception as exc:\n"
    "    refused = 'budget' in str(exc).lower()\n"
    "print('refused past budget:', refused)\n"
    "raise SystemExit(0 if refused else 1)")
if code != 0:
    failures.append(f"the session meter did not refuse past its budget: {out.strip()}")
else:
    sys.stdout.write("  " + out.strip().splitlines()[-1] + "\n")
stop_daemon(proc)

if failures:
    for line in failures:
        sys.stderr.write(f"AGENT IMAGE FAILURE: {line}\n")
    sys.exit(1)
print("agent image ok: oracle reachable, weights sealed, session meter enforcing")
