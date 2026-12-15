"""Compile the game and the policy network into build/libtask.so beside this file.

    python3 build_native.py

Compiled for the baseline x86-64 instruction set (no -march), so that every machine runs the same
instructions of this library (glibc still picks its own expf by the CPU, the FMA variant on every
machine measured) and a policy plays the same actions on each.
"""

from pathlib import Path
import runpy
import subprocess

ROOT = Path(__file__).resolve().parent
config = runpy.run_path(str(ROOT / "config.py"))
build = ROOT / "build"
build.mkdir(exist_ok=True)
header = "\n".join(f"#define TASK_{key} {config[key]}" for key in ("OBS", "PLAYERS", "CAP"))
header += f"\n#define TASK_HEADS {len(config['ACTION_SIZES'])}\n#define TASK_LOGITS {sum(config['ACTION_SIZES'])}\n"
header += "#define TASK_ACTION_SIZES {" + ",".join(map(str, config["ACTION_SIZES"])) + "}\n"
header += "#define TASK_KINDS 1\n"
(build / "task_config.h").write_text(header)
target = build / "libtask.so"
temporary = target.with_suffix(".so.tmp")
try:
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-shared",
            "-fPIC",
            "-fopenmp",
            "-fvisibility=hidden",
            "-DPUFFER_HEADLESS",
            "-DPRECISION_FLOAT",
            "-I" + str(build),
            "-I" + str(ROOT / "pufferlib/src"),
            "-I" + str(ROOT / "pufferlib/ocean/craftax"),
            str(ROOT / "native.c"),
            "-lm",
            "-lopenblas",
            "-o",
            str(temporary),
        ],
        check=True,
    )
    temporary.replace(target)
finally:
    temporary.unlink(missing_ok=True)
print(target)
