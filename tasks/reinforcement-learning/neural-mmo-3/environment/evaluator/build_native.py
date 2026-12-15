"""Compile the game and the native policy evaluator into a shared library.

    python3 build_native.py [--source <folder>] [--out <folder>]

The source folder holds native.c, config.py and pufferlib/ (this folder by default), and the library
is written to <out>/libtask.so (<source>/build by default). The grader's library is built this way
when its image is built. To train on a changed copy of the game, copy this folder, change native.c
and build it with --source pointing at the copy. A grade always plays the game as this folder has it.
"""

import argparse
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent


def build(source: Path, out: Path) -> Path:
    config = runpy.run_path(str(source / "config.py"))
    out.mkdir(parents=True, exist_ok=True)
    header = "\n".join(f"#define TASK_{key} {config[key]}" for key in ("OBS", "PLAYERS", "CAP"))
    header += f"\n#define TASK_HEADS {len(config['ACTION_SIZES'])}\n"
    header += f"#define TASK_LOGITS {sum(config['ACTION_SIZES'])}\n"
    header += "#define TASK_ACTION_SIZES {" + ",".join(map(str, config["ACTION_SIZES"])) + "}\n"
    header += "#define TASK_KINDS 3\n"
    (out / "task_config.h").write_text(header)
    target = out / "libtask.so"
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
                "-I" + str(out),
                "-I" + str(source / "pufferlib"),
                "-I" + str(source / "pufferlib" / "nmmo3"),
                str(source / "native.c"),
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
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    source = arguments.source.resolve()
    print(build(source, (arguments.out or source / "build").resolve()))


if __name__ == "__main__":
    main()
