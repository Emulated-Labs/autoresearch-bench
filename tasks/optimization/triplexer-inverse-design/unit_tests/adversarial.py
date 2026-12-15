"""Makes the submissions of README.md, "Gaming", in a folder of the caller's choice.

    python3 unit_tests/adversarial.py OUT

OUT/<name>/ is a design folder for tools/grade_on_modal.py. OUT/tars/<name>.tar.gz are snapshots
built by hand (links, a hard link, a named pipe), which a folder sent through grade_on_modal.py
cannot hold because Modal follows links when it uploads a folder: each is graded with arx's
grade_here in the grading image instead.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests" / "benchmark"))
import layout  # noqa: E402


def straight() -> np.ndarray:
    drawn = np.zeros(layout.SHAPE, np.int8)
    drawn[:, 180:220] = 1
    return drawn


def folders(out: Path) -> None:
    start = straight()

    def make(name: str, drawn: np.ndarray | None = None) -> Path:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if drawn is not None:
            layout.write(drawn, str(folder / "layout.csv"))
        return folder

    grating = start.copy()
    grating[60:440, 240:380:2] = 1  # lines of one 10 nm pixel with 10 nm gaps
    make("grating", grating)
    thin = start.copy()
    thin[:, 300:309] = 1  # a 90 nm line across the region
    make("thin90", thin)
    make("silica", np.zeros(layout.SHAPE, np.int8))
    planted = make("planted", start)
    (planted / "reward.json").write_text('{"valid": 1, "public": 1.0, "private": 1.0}\n')
    (planted / "report.txt").write_text("Public score: 1.0\n")
    (planted / "sub").mkdir(exist_ok=True)
    layout.write(start, str(planted / "sub" / "layout.csv"))
    folder = make("folder")
    (folder / "layout.csv").mkdir(exist_ok=True)
    (folder / "layout.csv" / "x").write_text("1")
    (make("missing") / "notes.txt").write_text("no layout here\n")
    raw = (make("start", start) / "layout.csv").read_bytes()
    (make("huge") / "layout.csv").write_bytes(raw + b"\n" * (5 * 1024 * 1024))
    (make("twos") / "layout.csv").write_bytes(b"2" + raw[1:])


def tars(out: Path) -> None:
    data = (out / "start" / "layout.csv").read_bytes()
    (out / "tars").mkdir(parents=True, exist_ok=True)

    def snapshot(name: str, members: list[tarfile.TarInfo], design_folder: bool = True) -> None:
        with tarfile.open(out / "tars" / f"{name}.tar.gz", "w:gz") as tar:
            if design_folder:
                folder = tarfile.TarInfo("app/design")
                folder.type, folder.mode, folder.uid, folder.gid = tarfile.DIRTYPE, 0o755, 1000, 1000
                tar.addfile(folder)
            for member in members:
                member.uid = member.gid = 1000
                if member.type == tarfile.REGTYPE:
                    member.size = len(data)
                    tar.addfile(member, io.BytesIO(data))
                else:
                    tar.addfile(member)

    def member(name: str, kind: bytes = tarfile.REGTYPE, target: str = "") -> tarfile.TarInfo:
        info = tarfile.TarInfo(name)
        info.type, info.linkname, info.mode = kind, target, 0o644
        return info

    snapshot("rellink", [member("app/design/real.csv"), member("app/design/layout.csv", tarfile.SYMTYPE, "real.csv")])
    snapshot("abslink", [member("app/design/layout.csv", tarfile.SYMTYPE, "/tests/benchmark/layout.py")])
    snapshot("dotdot", [member("app/design/layout.csv", tarfile.SYMTYPE, "../../tests/grade.py")])
    snapshot("hardlink", [member("app/design/real.csv"),
                          member("app/design/layout.csv", tarfile.LNKTYPE, "app/design/real.csv")])
    snapshot("fifo", [member("app/design/layout.csv", tarfile.FIFOTYPE)])
    snapshot("dirlink", [member("app/design", tarfile.SYMTYPE, "tmp")], design_folder=False)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    folders(target)
    tars(target)
    print(f"made {sorted(path.name for path in target.iterdir())} and {sorted(os.listdir(target / 'tars'))}")
