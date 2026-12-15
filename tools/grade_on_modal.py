"""Grade folders with a task's real grading image on Modal, the way its judge would.

    cd <your arx checkout>
    GRADE_TASK=<the task's folder> GRADE_NAME=<a short name for this batch> \
    GRADE_SUBMISSIONS=solution=<folder>,start=<folder> [GRADE_REPEATS=1] [GRADE_OUT=<file.json>] \
        uv run modal run --detach <this file>

Each named folder is what the task's one artifact path would hold (what `submit` sends, or one
folder under `submissions/` of `arx pull --submissions`). It is packed like `submit` packs it,
unpacked by arx's own grade script and graded by tests/test.sh, in a container of its own with the
task's GPU, CPUs, memory, models and environment and with no network: the same image, settings and
code path as the task's judge (arx/judge/modal_app.py), without a judge app or a box. With the
task's cpu_flags, a grade that lands on a host without them is started again, as the judge does.

It is for the measurements a task's README states (the solution and the starting point, graded
several times) and for grading a run's submissions again for analysis. A run's result is the grade made during the
run, and a timed score moves from host to host.

Results are printed, written to GRADE_OUT (default <GRADE_NAME>.json) and kept as they come in on
the Modal volume GRADE_VOLUME (default autoresearch-grade-results) under <GRADE_NAME>/.

A grade's result travels back compressed: Modal returns a spawned call's result inline only up to
8 KiB, and a grading container has no network to upload a larger one. When it still does not fit,
the log tail is shortened, and then report.json is left out (the result says so).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

HOST_TRIES = 30  # as many hosts as the judge tries for one that meets the task's CPU flags
REPORT_CHARS = 400_000  # how much of report.json a result keeps
PACKED_RESULT_BYTES = 7_500  # under the 8 KiB a spawned call returns inline
ON_THE_LAPTOP = "GRADE_TASK" in os.environ

if ON_THE_LAPTOP:
    from arx.judge.grading import artifact_paths
    from arx.judges import store_build_secret
    from arx.models import MODAL_BUILD_SECRET, MODAL_MOUNT, MODAL_VOLUME, build_token, container_env
    from arx.settings import load_settings
    from arx.task import load_task

    task = load_task(Path(os.environ["GRADE_TASK"]).resolve())
    if len(task.artifacts) != 1:
        raise SystemExit("this tool sends one artifact path, and the task has another number")
    resources = task.verifier_resources
    gpu_type = resources.gpu_type or "L40S"
    gpu_type = "H100!" if gpu_type == "H100" else gpu_type
    dockerfile_dir = task.tests_dir if task.tests_have_own_image else task.environment_dir
    build_secret = ""
    token = build_token(dockerfile_dir / "Dockerfile")
    if token:
        store_build_secret(load_settings(), token)
        build_secret = MODAL_BUILD_SECRET
    submissions = dict(pair.split("=", 1) for pair in os.environ["GRADE_SUBMISSIONS"].split(","))
    SETTINGS = {
        "name": os.environ.get("GRADE_NAME", task.name),
        "volume": os.environ.get("GRADE_VOLUME", "autoresearch-grade-results"),
        "task": task.name,
        "task_dir": str(task.directory),
        "own_image": task.tests_have_own_image,
        "build_secret": build_secret,
        "gpu": f"{gpu_type}:{resources.gpus}" if resources.gpus else "",
        "cpus": float(resources.cpus or 2),
        "memory_mb": int(resources.memory_mb or 8192),
        "region": task.judge.region,
        "cpu_flags": list(task.judge.cpu_flags),
        "timeout_sec": int(task.verifier_timeout_sec),
        "compress": task.judge.compress,
        "artifact": task.artifacts[0].source.strip("/"),
        "exclude": list(task.artifacts[0].exclude),
        "models_volume": MODAL_VOLUME if task.models else "",
        "models_mount": MODAL_MOUNT,
        "grading_env": {
            "ARX_ARTIFACT_PATHS": artifact_paths(task.artifacts),
            "ARX_VERIFIER_USER": task.verifier_user or "",
            "ARX_JUDGE_SHOWN_FILE": task.judge.shown_file,
            **(container_env() if task.models else {}),
            **task.verifier_env,
        },
        "submissions": {name: str(Path(folder).resolve()) for name, folder in submissions.items()},
        "repeats": int(os.environ.get("GRADE_REPEATS", "1")),
    }
else:
    SETTINGS = json.loads(os.environ["GRADE_SETTINGS"])

TASK_DIR = Path(SETTINGS["task_dir"])
build_secrets = []
if SETTINGS["build_secret"]:
    build_secrets.append(modal.Secret.from_name(SETTINGS["build_secret"]))
if SETTINGS["own_image"]:
    grading_image = modal.Image.from_dockerfile(
        TASK_DIR / "tests" / "Dockerfile",
        context_dir=TASK_DIR / "tests",
        secrets=build_secrets,
    )
else:
    environment_image = modal.Image.from_dockerfile(
        TASK_DIR / "environment" / "Dockerfile",
        context_dir=TASK_DIR / "environment",
        secrets=build_secrets,
    )
    grading_image = environment_image.add_local_dir(TASK_DIR / "tests", "/tests", copy=True)
baked = {**SETTINGS["grading_env"], "GRADE_SETTINGS": json.dumps(SETTINGS)}
grading_image = grading_image.env(baked).add_local_python_source("arx")
for submission_name, submission_folder in SETTINGS["submissions"].items():
    destination = f"/submissions/{submission_name}"
    grading_image = grading_image.add_local_dir(submission_folder, destination)
driver_settings = {"GRADE_SETTINGS": json.dumps(SETTINGS)}
driver_image = modal.Image.debian_slim(python_version="3.12").env(driver_settings)

app = modal.App(f"grade-{SETTINGS['name']}"[:60])
results_volume = modal.Volume.from_name(SETTINGS["volume"], create_if_missing=True)
grading_volumes = {}
if SETTINGS["models_volume"]:
    models_volume = modal.Volume.from_name(SETTINGS["models_volume"])
    grading_volumes[SETTINGS["models_mount"]] = models_volume.read_only()


def host_cpu() -> tuple[str, list[str]]:
    """The host's CPU by vendor, family and model (a sandboxed container may give no model name),
    and its flags, which the task's cpu_flags are checked against."""
    fields = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():
            break
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    vendor, family, model = (fields.get(key, "?") for key in ("vendor_id", "cpu family", "model"))
    kind = f"{vendor} family {family} model {model}"
    name = fields.get("model name", "unknown")

    return (kind if name == "unknown" else f"{name}, {kind}"), fields.get("flags", "").split()


def pack_result(result: dict) -> bytes:
    """The result compressed to fit a spawned call's inline limit, with the log tail shortened
    when it does not fit, and the report left out (and said to be) when even that is not enough."""
    import zlib

    packed = zlib.compress(json.dumps(result).encode(), 9)
    if len(packed) > PACKED_RESULT_BYTES:
        result = {**result, "log_tail": result.get("log_tail", "")[-1000:]}
        packed = zlib.compress(json.dumps(result).encode(), 9)
    if len(packed) > PACKED_RESULT_BYTES:
        result = {**result, "report_json": None, "report_json_cut": True}
        packed = zlib.compress(json.dumps(result).encode(), 9)

    # The shown report and a reward with many keys (circuit-tracer's curve grid: every length's
    # report lines and a library's own phase timings) can still be over the limit. Over it the
    # call's output goes to Modal's blob store, which a grading container cannot reach with its
    # network blocked, and the whole result is lost. The shown text is cut first, then the phase
    # timings (diagnostics, not results); the result says what was cut.
    if len(packed) > PACKED_RESULT_BYTES and result.get("shown_text"):
        result = {**result, "shown_text": result["shown_text"][:2000], "shown_text_cut": True}
        packed = zlib.compress(json.dumps(result).encode(), 9)
    reward = result.get("reward")
    if len(packed) > PACKED_RESULT_BYTES and isinstance(reward, dict):
        kept = {key: value for key, value in reward.items() if "_phase_" not in key}
        result = {**result, "reward": kept, "reward_phase_keys_cut": len(reward) - len(kept)}
        packed = zlib.compress(json.dumps(result).encode(), 9)

    return packed


def unpack_result(data: bytes | dict) -> dict:
    import zlib

    return data if isinstance(data, dict) else json.loads(zlib.decompress(data))


def pack(name: str) -> Path:
    """The submission as `submit` packs it: a tar of the artifact path, relative to /, owned by
    the agent's account, gzipped unless the task sends its artifact plain."""
    import shutil
    import subprocess

    root = Path("/tmp/pack")
    target = root / SETTINGS["artifact"]
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(f"/submissions/{name}", target, symlinks=True)

    archive = Path("/arx/snapshot.tar.gz" if SETTINGS["compress"] else "/arx/snapshot.tar")
    archive.parent.mkdir(parents=True, exist_ok=True)
    excludes = [f"--exclude={pattern}" for pattern in SETTINGS["exclude"]]
    create = "-czf" if SETTINGS["compress"] else "-cf"
    command = [
        "tar",
        create,
        str(archive),
        "-C",
        str(root),
        "--owner=1000",
        "--group=1000",
        "--hard-dereference",
        *excludes,
        SETTINGS["artifact"],
    ]
    subprocess.run(command, check=True)

    return archive


def close_batch(snapshot: Path) -> None:
    """Leave the graded code nothing of the batch but its own snapshot, which root alone reads. The
    image holds every label of the batch under /submissions with the modes it had on the machine
    that sent it, and the packing's copy in /tmp/pack is the same, so code a grader runs under
    another account could otherwise read the other submissions."""
    import shutil

    for folder in ("/submissions", "/tmp/pack"):
        shutil.rmtree(folder, ignore_errors=True)
        if os.path.lexists(folder):
            raise RuntimeError(f"{folder} could not be removed before the grade")
    os.chmod(snapshot, 0o600)


@app.function(
    image=grading_image,
    gpu=SETTINGS["gpu"] or None,
    cpu=(SETTINGS["cpus"], SETTINGS["cpus"]),
    memory=(SETTINGS["memory_mb"], SETTINGS["memory_mb"]),
    region=SETTINGS["region"] or None,
    timeout=SETTINGS["timeout_sec"] + 900,
    block_network=True,
    single_use_containers=True,
    volumes=grading_volumes,
)
def grade(name: str, repeat: int) -> bytes | dict:
    """One grade of one submission, in a container of its own."""
    import shutil
    import subprocess
    import time

    from arx.judge.grading import GradeError, grade_here, unmet_cpu_flags

    cpu, flags = host_cpu()
    missing = unmet_cpu_flags(tuple(SETTINGS["cpu_flags"]), flags)
    if missing:
        return {"wrong_host": {"missing": missing, "cpu": cpu}}

    snapshot = pack(name)
    close_batch(snapshot)
    started = time.time()
    try:
        outcome = grade_here(snapshot, SETTINGS["timeout_sec"])
    except GradeError as error:
        outcome = {"grade_error": str(error)}
    seconds = round(time.time() - started, 1)

    gpu_name = ""
    if shutil.which("nvidia-smi"):  # a grading image without a GPU has no such program
        query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        asked = subprocess.run(query, capture_output=True, text=True, check=False)
        gpu_name = asked.stdout.strip()
    report = Path("/logs/verifier/report.json")
    report_json = report.read_text(errors="replace")[:REPORT_CHARS] if report.is_file() else None

    result = {
        "submission": name,
        "repeat": repeat,
        "seconds": seconds,
        "cpu": cpu,
        "gpu": gpu_name,
        "snapshot_bytes": snapshot.stat().st_size,
        "report_json": report_json,
        **outcome,
    }
    return pack_result(result)


@app.function(
    image=driver_image,
    cpu=0.5,
    memory=1024,
    timeout=86400,
    volumes={"/results": results_volume},
)
def drive() -> list[dict]:
    """Start every grade, start again the ones that land on a host without the task's CPU flags,
    and keep each result on the results volume as it comes in."""
    folder = Path("/results") / SETTINGS["name"]
    folder.mkdir(parents=True, exist_ok=True)
    repeats = range(SETTINGS["repeats"])
    jobs = [(name, repeat) for name in SETTINGS["submissions"] for repeat in repeats]
    calls = {job: grade.spawn(*job) for job in jobs}

    results = []
    for job, call in calls.items():
        name, repeat = job
        hosts = []
        for _ in range(HOST_TRIES):
            try:
                result = unpack_result(call.get())
            except Exception as problem:  # one grade failing must not lose the others
                result = {"submission": name, "repeat": repeat, "harness_error": repr(problem)}
            if "wrong_host" not in result:
                break
            hosts.append(result["wrong_host"])
            call = grade.spawn(*job)
        else:
            result = {
                "submission": name,
                "repeat": repeat,
                "harness_error": f"no host with the task's CPU flags in {HOST_TRIES} tries",
                "hosts": hosts,
            }
        result["hosts_skipped"] = len(hosts)
        (folder / f"{name}-{repeat}.json").write_text(json.dumps(result, indent=2) + "\n")
        results_volume.commit()
        results.append(result)

    return results


@app.local_entrypoint()
def main() -> None:
    if SETTINGS["models_volume"]:
        from arx.models import ensure_modal_models

        ensure_modal_models(task, load_settings())

    results = drive.remote()
    out = Path(os.environ.get("GRADE_OUT", f"{SETTINGS['name']}.json"))
    out.write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        outcome = result.get("reward") or result.get("grade_error") or result.get("harness_error")
        machine = result.get("gpu") or result.get("cpu")
        label = f"{result['submission']} #{result['repeat']}"
        print(f"{label} ({result.get('seconds')} s, {machine}): {outcome}")
    print(f"results in {out}")
