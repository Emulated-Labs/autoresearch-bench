"""The engine settings: how the inference engine runs and how much of the work a grading does, never what it decodes.
A setting here may change which requests share a batch, and so a sampled reply's exact text, or how many
seeds and items a grading averages, and so how noisy one grading is, but not what a grading is worth in expectation:
the reward-defining settings (the scored set, the reply length, the context, the stop strings, the timeouts) live in
spec.json, protocol.json and model.json, and nothing here can reach them.

engine.json, a family file beside model.json (tests/task/engine.json; the agent's copy is environment/engine.json):

    {"backend": "vllm",
     "default": {"gpu_memory_utilization": 0.6, "graphs": false, "max_num_seqs": null,
                 "graphs_max_num_seqs": null, "engines": "one", "seeds": 1, "subset": null},
     "gpus": {"H100": {...}, "H200": {...}},   # by the GPU's name as nvidia-smi gives it, the longest key it contains
     "agent": {"gpu_memory_utilization": 0.85},   # the agent's own run of evaluate.py
     "checks": {...}}                          # what was measured for the family: its start check, its paired test

Two backends: "vllm" (CUDA, the default) and "vllm-tpu" (vLLM on TPU through tpu-inference, a family whose images
carry it). Each has its own keys, BACKEND_SETTINGS, so a TPU family's engine.json can't carry a GPU key or the other
way round; the backend itself is the family's alone (engine.json "backend"), never a task's or a run's.

The vllm keys (SETTINGS):
- gpu_memory_utilization: the engine's share of each GPU's memory, weights and cache together. The weights set its
  floor: 0.6 of an 80 GB H100 is below a 27B model's 51 GiB.
- graphs: CUDA graphs (vLLM's own default) or eager mode. The same decoding either way; a family turns graphs on once
  its paired test (graphs against eager, the same checkpoints) shows the same scores. Under graphs vLLM compiles the
  model, with Inductor's deterministic mode (GRAPHS_COMPILATION), so a regrade decodes the same text.
- max_num_seqs: how many sequences the engine runs at once in eager mode; null leaves it to vLLM (1024 on an H100 or
  an H200).
- graphs_max_num_seqs: the same under CUDA graphs, where every captured batch size holds memory (Qwen3.5 9B's base
  model did not start at vLLM's 1024 on an H100; its family sets 256).
- engines: "one", a single engine on the first GPU, or "per_gpu", an engine on every GPU the judge is given, each
  in a process of its own (inference/engines.py), the items of each call split across them with the seeds they
  have on one. The GPUs are counted by gpu_listing(); where none can be counted, "per_gpu" is refused
  (engine_count), never run as one engine.
- seeds: how many of the fixed seeds the grading averages (1 to 5; one by default).
- subset: null, every item of the scored set; or a share of it (a fraction, 0.25) or a count of items (an integer,
  200), drawn by draw_subset: within each category, the items whose sha256("subset:" + id) sorts first, in
  proportion to the category's size and at least one of each. The same items every grading, chosen by no one. A list
  of items can't be given: grading chosen items is another benchmark, a task of its own with its own anchors.

seeds and subset (GRADING) are the grading's: neither changes the expected score, only how noisy one grading is. A
random subset is an unbiased draw of the scored set, so a task that grades one keeps the anchors measured on every
item, and a copy of it made to measure a reference grades every item. They are the same on every GPU and never the
agent's run, whose caller says --seeds and --limit itself: engine.json sets them in its "default" alone, a task in
spec.json's "engine", and an entry under "gpus", "tpus" or "agent" that names one is refused.

The vllm-tpu keys (TPU_SETTINGS):
- gpu_memory_utilization: vLLM's own name, the engine's share of each chip's HBM. A chip is held by one process at a
  time, so nothing else shares it: the default is 0.9.
- max_num_seqs: as for vllm; null leaves it to vllm-tpu.
- chips: "all", one engine across every chip the judge is given (tensor parallel), or a number of them. One engine a
  chip is not offered: it is untested.
- enable_prefix_caching, enable_chunked_prefill: vLLM's own switches, null for vllm-tpu's defaults (both on). They
  don't decide whether a set decodes the same twice; where the engine core runs does (TPU_ENV). Prefix caching
  saves the prefill of a conversation resent every turn, which agentic judges do.
- seeds, subset: as for vllm (GRADING). Each seed is another pass under the engine's one seed.
On TPU there are no CUDA graphs (XLA compiles every shape it meets, the start's long part) and no per-request seed:
vllm-tpu refuses one, so the client sends none and the record says so. The engine entries for an
accelerator are under "tpus", keyed as TPU_ACCELERATOR_TYPE names it ("v6e-1", "v6e-4"), the longest key it contains.
The chips are counted by chip_listing(): TPU_VISIBLE_CHIPS where it is set, else the chip devices in /dev (/dev/vfio/N
on v5e and later, /dev/accelN before).

Later wins: the built-in DEFAULTS, the family's "default", its entry for the GPU found, then on the judge's side the
task's own (spec.json "engine", and the older keys LEGACY_SPEC_KEYS), on the agent's side the family's "agent", then
the run's (ENGINE_SETTINGS, a JSON object), then a caller's last word (evaluate.py's --gpu-memory-utilization). A GPU the
file does not list takes the family's "default", so a judge always starts. spec.json's final_eval_seeds, the older
key, reads as seeds. resolve() returns the settings and, for the record, where each one came from (report.json carries
it under detail.engine).

Stdlib only: the judge's grader reads it before any engine starts.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

BACKENDS = ("vllm", "vllm-tpu")
ENGINES = ("one", "per_gpu")
ENV = "ENGINE_SETTINGS"  # the run's settings, a JSON object: set by whoever runs a grading, never by a task


def _chips(value: Any) -> bool:
    return value == "all" or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)


def _share(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.05 <= value <= 0.98


def _seqs(value: Any) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _subset(value: Any) -> bool:
    """null (every item), a share strictly between 0 and 1, or a count of at least one item."""
    if value is None:
        return True
    if isinstance(value, float):
        return 0 < value < 1
    return _int(value) and value >= 1


MAX_SEEDS = 5  # the fixed seeds (evaluation/contracts.py FINAL_EVAL_SEEDS)


SETTINGS = {
    "gpu_memory_utilization": _share,
    "graphs": lambda value: isinstance(value, bool),
    "max_num_seqs": _seqs,
    "graphs_max_num_seqs": _seqs,
    "engines": lambda value: value in ENGINES,
    "seeds": lambda value: _int(value) and 1 <= value <= MAX_SEEDS,
    "subset": _subset,
}
DEFAULTS: dict[str, Any] = {
    "gpu_memory_utilization": 0.6,
    "graphs": False,
    "max_num_seqs": None,
    "graphs_max_num_seqs": None,
    "engines": "one",
    "seeds": 1,
    "subset": None,
}


def _switch(value: Any) -> bool:
    return value is None or isinstance(value, bool)


TPU_SETTINGS = {
    "gpu_memory_utilization": _share,
    "max_num_seqs": _seqs,
    "chips": _chips,
    "enable_prefix_caching": _switch,
    "enable_chunked_prefill": _switch,
    "seeds": SETTINGS["seeds"],
    "subset": _subset,
}
TPU_DEFAULTS: dict[str, Any] = {
    "gpu_memory_utilization": 0.9,
    "max_num_seqs": None,
    "chips": "all",
    "enable_prefix_caching": None,
    "enable_chunked_prefill": None,
    "seeds": 1,
    "subset": None,
}
BACKEND_SETTINGS = {"vllm": SETTINGS, "vllm-tpu": TPU_SETTINGS}
BACKEND_DEFAULTS = {"vllm": DEFAULTS, "vllm-tpu": TPU_DEFAULTS}
# the engine.json entries by accelerator, and what the accelerator's name is read from
BACKEND_ENTRIES = {"vllm": "gpus", "vllm-tpu": "tpus"}
GRADING = ("seeds", "subset")  # the grading's, not the engine's: never per GPU, never the agent's run
# spec.json keys from before engine.json, read as the engine settings they name: a task's memory share (the formal
# mathematics tasks' graders read it), the fast judge (graphs on an engine per GPU; its one seed and its scored set
# alone are every judge's now), and the seeds (final_eval_seeds)
LEGACY_SPEC_KEYS = ("gpu_memory_utilization", "fast_judge", "final_eval_seeds")


def backend_of(settings: Mapping[str, Any]) -> str:
    """The backend resolved settings run on: a settled set carries "backend" where it isn't vllm (settle)."""
    return settings.get("backend", "vllm")


def check(settings: Mapping[str, Any], where: str, backend: str | None = None) -> dict[str, Any]:
    """The settings, refused where a key is unknown to the backend or a value is out of bounds. backend: the family's;
    None reads it from the settings themselves (a settled set handed on, as the judge hands evaluate.py its own). A
    "backend" key is only ever the settled record of the family's, so one that names another backend is refused."""
    backend = backend_of(settings) if backend is None else backend
    if backend not in BACKENDS:
        raise ValueError(f"{where}: backend {backend!r}; this judge runs {BACKENDS}")
    if backend_of(settings) != backend and "backend" in settings:
        raise ValueError(f"{where}: backend {settings['backend']!r}, and the family's engine is {backend!r}")
    table = BACKEND_SETTINGS[backend]
    unknown = sorted(set(settings) - set(table) - {"backend"})
    if unknown:
        raise ValueError(f"{where}: {backend} engine settings take no {unknown} (they take {sorted(table)})")
    for key, value in settings.items():
        if key != "backend" and not table[key](value):
            raise ValueError(f"{where}: engine setting {key} = {value!r} is out of bounds")
    return dict(settings)


def spec_settings(spec: Mapping[str, Any], backend: str = "vllm") -> dict[str, Any]:
    """A task's own engine settings from its spec.json: its "engine" block, over what its older keys say. The fast
    judge is CUDA graphs on an engine a GPU, which a TPU engine hasn't got: a TPU task's spec.json doesn't set it."""
    out: dict[str, Any] = {}
    if spec.get("fast_judge"):
        if backend != "vllm":
            raise ValueError(f"spec.json: fast_judge is CUDA graphs on an engine a GPU, and this family's engine is "
                             f"{backend}: take the key out")
        out.update(graphs=True, engines="per_gpu")
    if "gpu_memory_utilization" in spec:
        out["gpu_memory_utilization"] = float(spec["gpu_memory_utilization"])
    if spec.get("final_eval_seeds"):
        out["seeds"] = int(spec["final_eval_seeds"])
    out.update(spec.get("engine") or {})
    return check(out, "spec.json", backend)


def engine_only(settings: Mapping[str, Any], where: str, backend: str | None = None) -> dict[str, Any]:
    """check(), refusing the grading's settings (GRADING) too: an entry for one GPU or TPU type, or the agent's."""
    named = sorted(set(settings) & set(GRADING))
    if named:
        raise ValueError(f"{where}: {named} are the grading's, the same on every GPU and never the agent's run; set "
                         f"them in engine.json's default or spec.json's engine")
    return check(settings, where, backend)


def _nvml() -> tuple[int, str | None] | None:
    """The NVIDIA driver's own count of this container's GPUs and the first one's name, through NVML
    (libnvidia-ml.so.1, the library CUDA itself loads), with no binary needed; None where the library is missing or
    does not answer."""
    import ctypes

    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    try:
        if lib.nvmlInit_v2() != 0:
            return None
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return None
        name = None
        handle = ctypes.c_void_p()
        buffer = ctypes.create_string_buffer(96)
        if count.value and lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0 \
                and lib.nvmlDeviceGetName(handle, buffer, 96) == 0:
            name = buffer.value.decode(errors="replace").strip() or None
        return int(count.value), name
    except (AttributeError, OSError):
        return None
    finally:
        try:
            lib.nvmlShutdown()
        except (AttributeError, OSError):
            pass


def _smi(query: str) -> list[str] | None:
    """One column of nvidia-smi's GPU listing, None where the binary is missing or fails."""
    try:
        done = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if done.returncode != 0:
        return None
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def gpu_listing() -> tuple[list[str], str]:
    """The GPUs this process may use, by index, and where that came from: CUDA_VISIBLE_DEVICES where it is set (an
    empty value is no GPU), else the driver's own count (NVML), else nvidia-smi; ([], "none") where none of them
    answers. Docker's NVIDIA runtime sets NVIDIA_VISIBLE_DEVICES and not CUDA_VISIBLE_DEVICES, so in a container the
    count is the driver's: NVML first, because it needs no binary in the image."""
    said = os.environ.get("CUDA_VISIBLE_DEVICES")
    if said is not None:
        return [gpu.strip() for gpu in said.split(",") if gpu.strip()], "CUDA_VISIBLE_DEVICES"
    found = _nvml()
    if found is not None:
        return [str(index) for index in range(found[0])], "nvml"
    listed = _smi("index")
    if listed is not None:
        return listed, "nvidia-smi"
    return [], "none"


def visible_gpus() -> list[str]:
    """The GPUs this process may use, by index (gpu_listing)."""
    return gpu_listing()[0]


def gpu_name() -> str | None:
    """The first visible GPU's name ("NVIDIA H100 80GB HBM3"), from NVML, else nvidia-smi; None without one. A
    verifier's GPUs are of one type."""
    found = _nvml()
    if found is not None and found[1]:
        return found[1]
    names = _smi("name")
    return names[0] if names else None


def chip_listing(dev: Path | str = "/dev") -> tuple[list[str], str]:
    """The TPU chips this process may use, and where that came from: TPU_VISIBLE_CHIPS where it is set (an empty value
    is no chip), else the chip devices the container was given, /dev/vfio/<n> (v5e and later; /dev/vfio/vfio is the
    VFIO control file, not a chip) or /dev/accel<n> (earlier TPUs); ([], "none") where there are none. Nothing here
    opens a chip: a TPU is held by one process at a time, and the grader's process must leave it to the engine's."""
    said = os.environ.get("TPU_VISIBLE_CHIPS")
    if said is not None:
        return [chip.strip() for chip in said.split(",") if chip.strip()], "TPU_VISIBLE_CHIPS"
    dev = Path(dev)
    vfio = sorted((p.name for p in (dev / "vfio").glob("*") if p.name.isdigit()), key=int) \
        if (dev / "vfio").is_dir() else []
    if vfio:
        return vfio, "/dev/vfio"
    accel = sorted((p.name[len("accel"):] for p in dev.glob("accel*") if p.name[len("accel"):].isdigit()), key=int)
    if accel:
        return accel, "/dev/accel"
    return [], "none"


def accelerator_listing(backend: str = "vllm") -> tuple[list[str], str]:
    """The backend's devices this process may use: GPUs for vllm (gpu_listing), chips for vllm-tpu (chip_listing)."""
    return chip_listing() if backend == "vllm-tpu" else gpu_listing()


def tpu_name() -> str | None:
    """The TPU's accelerator type as libtpu reads it from the environment ("v6e-4"), None where it isn't set."""
    return os.environ.get("TPU_ACCELERATOR_TYPE") or None


def gpu_entry(engine: Mapping[str, Any], gpu: str | None, table: str = "gpus") -> str | None:
    """The key of engine.json's "gpus" (or "tpus", for a TPU family) that names this accelerator: the longest one its
    name contains, ignoring case."""
    if not gpu:
        return None
    found = [key for key in (engine.get(table) or {}) if key.lower() in gpu.lower()]
    return max(found, key=len) if found else None


def load(path: Path | str | None) -> dict[str, Any]:
    """engine.json, or {} where the task has none (the built-in DEFAULTS stand)."""
    if path is None or not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text())


def resolve(engine_file: Path | str | None, *, spec: Mapping[str, Any] | None = None, side: str = "judge",
            gpu: str | None = None, environ: Mapping[str, str] | None = None,
            last: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The engine settings for this run, later over earlier (the module's docstring): {"settings", "backend", "gpu",
    "gpu_entry", "sources"}, with "sources" naming where each setting came from. side is "judge" (the task's spec.json
    applies) or "agent" (engine.json's "agent" applies). gpu: the GPU's name, read from nvidia-smi when None. last:
    a caller's own settings, over everything (None values are skipped)."""
    return settle(load(engine_file), spec=spec, side=side, gpu=gpu, environ=environ, last=last)


def settle(engine: Mapping[str, Any], *, spec: Mapping[str, Any] | None = None, side: str = "judge",
           gpu: str | None = None, environ: Mapping[str, str] | None = None,
           last: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """resolve() for engine.json's contents already read. gpu: for a TPU family, the TPU's accelerator type (read
    from TPU_ACCELERATOR_TYPE when None)."""
    backend = engine.get("backend", "vllm")
    if backend not in BACKENDS:
        raise ValueError(f"engine.json: backend {backend!r}; this judge runs {BACKENDS}")
    environ = os.environ if environ is None else environ
    if gpu is None:
        gpu = tpu_name() if backend == "vllm-tpu" else gpu_name()
    table = BACKEND_ENTRIES[backend]
    # every entry checked, whichever accelerator and side this run is: a file that is wrong anywhere is wrong
    # everywhere
    for key, values in (engine.get(table) or {}).items():
        engine_only(values, f"engine.json {table}[{key}]", backend)
    engine_only(engine.get("agent") or {}, "engine.json agent", backend)
    entry = gpu_entry(engine, gpu, table)
    layers: list[tuple[str, Mapping[str, Any]]] = [
        ("built-in", BACKEND_DEFAULTS[backend]),
        ("engine.json default", check(engine.get("default") or {}, "engine.json default", backend)),
    ]
    if entry:
        layers.append((f"engine.json {table}[{entry}]",
                       engine_only(engine[table][entry], f"engine.json {table}[{entry}]", backend)))
    if side == "judge":
        layers.append(("spec.json", spec_settings(spec or {}, backend)))
    elif side == "agent":
        layers.append(("engine.json agent", engine_only(engine.get("agent") or {}, "engine.json agent", backend)))
    else:
        raise ValueError(f"side {side!r}: judge or agent")
    if environ.get(ENV):
        layers.append((ENV, check(json.loads(environ[ENV]), ENV, backend)))
    if last:
        layers.append(("caller", check({k: v for k, v in last.items() if v is not None}, "caller", backend)))
    settings: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for source, values in layers:
        for key, value in values.items():
            if key == "backend":  # the family's alone: a layer may only repeat it (check)
                continue
            settings[key] = value
            sources[key] = source
    if backend != "vllm":  # carried with the settings, so the judge's hand-off to evaluate.py names it
        settings["backend"] = backend
        sources["backend"] = "engine.json"
    return {"settings": settings, "backend": backend, "gpu": gpu, "gpu_entry": entry, "sources": sources}


def engine_count(settings: Mapping[str, Any], visible: int, source: str = "") -> int:
    """How many engines the settings start on `visible` GPUs: one, or one per GPU. Engines per GPU with no GPU counted
    is refused, never one engine in silence: a judge sized for four engines would grade about four times as slowly, the
    same score, and outrun its time (an infrastructure failure, so the judge fails and the run is an error). A TPU
    engine is one, across its chips, and refused with no chip counted: JAX would otherwise start on the CPU."""
    if backend_of(settings) == "vllm-tpu":
        if visible < 1:
            raise RuntimeError(f"a TPU engine, and no TPU chip was counted (from {source or 'the listing'}: "
                               f"TPU_VISIBLE_CHIPS unset, no chip device in /dev); refusing to start")
        return 1
    if settings.get("engines") != "per_gpu":
        return 1
    if visible < 1:
        raise RuntimeError(f"engines per GPU, and no GPU was counted (from {source or 'the listing'}: "
                           f"CUDA_VISIBLE_DEVICES unset, NVML and nvidia-smi gave nothing); refusing to run one engine")
    return visible


SUBSET_SALT = "subset:"
SUBSET_RULE = f'sha256("{SUBSET_SALT}" + id), lowest first within each category, in proportion and at least one of each'


def item_key(row: Mapping[str, Any]) -> str:
    """An item's key in its set's files (items.jsonl, answers.jsonl): its id, with its component's name in a mixture,
    whose components' ids may repeat (evaluation/mixture.py)."""
    if "id" not in row:
        raise ValueError("an item without an id: a subset is drawn by the items' ids")
    return f"{row['benchmark']}/{row['id']}" if "benchmark" in row else str(row["id"])


def draw_subset(rows: list[Mapping[str, Any]], subset: Any, by: str = "category") -> list[str]:
    """The keys (item_key) of the items a grading under `subset` decodes, in the file's order: every item for null;
    otherwise round(share x n) items, or the count, but never fewer than one of each group (the items of one category,
    by the `by` field, within one mixture component) nor more than every item. Each group gets one, and the rest go in
    proportion to the groups' other items, the largest remainders first; within a group, the items whose
    sha256(SUBSET_SALT + key) sorts first. So the draw is random but fixed: the same items every grading, chosen by no
    one, and a per-category metric keeps every category."""
    if not _subset(subset):
        raise ValueError(f"subset {subset!r} is out of bounds")
    keys = [item_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("ids repeat in the set: a subset is drawn by the items' ids")
    if subset is None or not keys:
        return keys
    groups: dict[str, list[str]] = {}
    for row, key in zip(rows, keys):
        groups.setdefault(f"{row.get('benchmark', '')}/{row.get(by, '')}", []).append(key)
    n, g = len(keys), len(groups)
    want = round(subset * n) if isinstance(subset, float) else subset
    want = max(g, min(n, want))
    if want >= n:
        return keys
    shares = {name: (want - g) * (len(members) - 1) / (n - g) for name, members in groups.items()}
    quota = {name: 1 + int(share) for name, share in shares.items()}
    for name in sorted(groups, key=lambda name: (-(shares[name] - int(shares[name])), name))[:want - sum(quota.values())]:
        quota[name] += 1
    order = lambda key: hashlib.sha256((SUBSET_SALT + key).encode()).hexdigest()  # noqa: E731
    chosen = {key for name, members in groups.items() for key in sorted(members, key=order)[:quota[name]]}
    return [key for key in keys if key in chosen]


# Under CUDA graphs vLLM compiles the model with torch.compile, whose backend, Inductor, times some kernels' configs once
# when the engine starts and keeps the fastest. Two block sizes of the fused residual add and RMSNorm time about the
# same, so gradings in fresh containers could keep different ones, round differently from the first token and decode
# different text (Qwen3.5 9B: none of 16 answers the same). Deterministic mode picks those configs by a
# fixed rule instead. It refuses vLLM's timed choice of combo kernels, so that goes to its rule too. Two full-length
# gradings in fresh containers on different H100s then gave the same 16 of 16 answers, at the same speed.
# Eager mode compiles nothing.
GRAPHS_COMPILATION = {"inductor_compile_config": {"deterministic": True, "benchmark_combo_kernel": False}}


def vllm_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """What the settings set on a vLLM engine: its memory share, eager mode or graphs (compiled in Inductor's
    deterministic mode, GRAPHS_COMPILATION), and its sequence cap (the graphs cap under graphs; nothing where the cap
    is null, so vLLM's own stands)."""
    graphs = bool(settings.get("graphs"))
    seqs = settings.get("graphs_max_num_seqs" if graphs else "max_num_seqs")
    out: dict[str, Any] = {"gpu_memory_utilization": float(settings["gpu_memory_utilization"]),
                           "enforce_eager": not graphs}
    if graphs:
        out["compilation_config"] = json.loads(json.dumps(GRAPHS_COMPILATION))  # a copy each engine may change
    if seqs is not None:
        out["max_num_seqs"] = int(seqs)
    return out


def tpu_vllm_settings(settings: Mapping[str, Any], chips: int) -> dict[str, Any]:
    """What the settings set on a vllm-tpu engine across `chips` chips: its share of each chip's HBM, tensor parallel
    over the chips it takes, its sequence cap and the two batching switches (nothing where one is null, so
    vllm-tpu's own stands). More chips asked for than the judge was given is refused."""
    wanted = chips if settings.get("chips", "all") == "all" else int(settings["chips"])
    if wanted > chips:
        raise RuntimeError(f"the engine settings ask for {wanted} TPU chips and the judge was given {chips}")
    out: dict[str, Any] = {"gpu_memory_utilization": float(settings["gpu_memory_utilization"]),
                           "tensor_parallel_size": wanted}
    if settings.get("max_num_seqs") is not None:
        out["max_num_seqs"] = int(settings["max_num_seqs"])
    for switch in ("enable_prefix_caching", "enable_chunked_prefill"):
        if settings.get(switch) is not None:
            out[switch] = bool(settings[switch])
    return out


def engine_kwargs(settings: Mapping[str, Any], chips: int = 0) -> dict[str, Any]:
    """What the settings set on the backend's engine: vllm_settings, or tpu_vllm_settings across `chips` chips."""
    if backend_of(settings) == "vllm-tpu":
        return tpu_vllm_settings(settings, chips)
    return vllm_settings(settings)


# What a TPU engine's process needs that its family's image can't know. JAX's CPU backend stays beside the TPU's,
# because vllm-tpu needs both; listing them makes JAX fail where the TPU doesn't start, never fall back to the
# CPU. TPU_NAME, any value, keeps vllm-tpu from asking the metadata server for the instance's name, which a firewalled
# container answers only when TCP gives up, about two minutes later. VLLM_ENABLE_V1_MULTIPROCESSING=0 runs
# the engine core in this process: in a process of its own (vLLM's default) its first steps can run before every
# request of a pass has arrived, and with one engine seed and none per request a reply's draws then depend on which
# requests shared each step. Two runs that way matched on 4 to 10 of 10 items, cold or with a warm compile cache;
# with the core in this process, on 10 of 10, cold and warm, at the same speed, and on 16 of 16
# at thinking length.
# Set only where unset: a runner's own wins.
TPU_ENV = {"JAX_PLATFORMS": "tpu,cpu", "TPU_NAME": "local-engine", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}


def tpu_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    """TPU_ENV set in `environ` (os.environ when None) where unset; returns what it set."""
    environ = os.environ if environ is None else environ
    added = {key: value for key, value in TPU_ENV.items() if not environ.get(key)}
    environ.update(added)
    return added
