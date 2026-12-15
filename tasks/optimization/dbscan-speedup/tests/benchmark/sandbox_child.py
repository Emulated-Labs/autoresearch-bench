"""The child process that runs a dbscan-torch library for sandbox.py. The library is imported here
and nowhere else, and the parent reads only the lines that start with "HFP " (anything else the
library prints is ignored). The parent holds the clock and compares the labels, so nothing timed or
compared here is trusted. Only the device and dtype of a returned tensor are read here, since they
exist nowhere else.

A session serves many calls on one device:

    python3 sandbox_child.py --session <labels> --device cpu|cuda
    child:  HFP READY                                   torch and the library are imported
    parent: EVAL <id> <points> <n> <cols> <eps> <min_samples> <repeats> <threads>
    child:  HFP DONE <id> OK <device> <dtype>           each call's labels in <labels>.<id>.<call>
    child:  HFP DONE <id> ERR                           the error in <labels>.<id>.err
    parent: TIME <id> <points> <n> <cols> <eps> <min_samples>
    child:  HFP DONE <id>                               the call's labels in <labels>.<id>
    parent: EXIT

EVAL makes `repeats` calls on one cloud and then one call at each thread count in `threads` (comma
separated, or "-" for none). Each call gets the points in a tensor of its own, read again from the
points file, and its labels go to a file of their own, numbered from 0: the parent checks that
they are identical. TIME makes one call on one cloud. A window of several calls is several TIME
commands, each with its own points file that the parent opens only for its call, so the clouds of
a window's later calls are never here while an earlier call runs. The parent's clock runs from
sending a command to reading its answer, so reading the command, loading the cloud, the call, a
CUDA synchronize, writing the labels and the answer line are all timed. All of that but the call
is the same work for every library. This process drops the points and the labels of a call
before it goes on, so the memory the parent samples is the library's and one call's points and
labels, and nothing left from an earlier call. An exception in a timed call ends this process.

On CUDA a call's cloud goes to the GPU and its labels come back through page-locked host memory
this process keeps between commands (Staging), which is several times faster than a copy through
memory made for the occasion. Those two copies are part of every library's time, and from
1,000,000 points up they are a visible part of a CUDA time.

A single call in a fresh process, for the check across processes:

    python3 sandbox_child.py --once <points> <n> <eps> <min_samples> <labels> --device cpu|cuda
    child:  HFP DONE        labels written
    child:  HFP ERR         the error in <labels>.err
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch import dtype as ValueType


class Staging:
    """Page-locked host memory, kept for the life of this process, that a command's points pass
    through on their way to the GPU and its labels on their way back. A copy between the GPU and
    page-locked memory is several times faster than one through memory made for the occasion,
    and it takes the same time every time. Not used on the CPU."""

    def __init__(self, torch: ModuleType) -> None:
        self.torch = torch
        self.kept: dict[str, Tensor] = {}

    def buffer(self, name: str, count: int, dtype: ValueType) -> Tensor:
        """The kept buffer of that name, made larger when it holds fewer than `count` values.
        Where memory cannot be locked it is ordinary memory, which is only slower."""
        kept = self.kept.get(name)
        if kept is None or kept.numel() < count:
            try:
                kept = self.torch.empty(count, dtype=dtype, pin_memory=True)
            except RuntimeError:
                kept = self.torch.empty(count, dtype=dtype)
            self.kept[name] = kept
        return kept[:count]


def read_points(
    staging: Staging, numpy: ModuleType, path: str, n: int, cols: int, device: str
) -> Tensor:
    """The one cloud of a points file: a float32 tensor of shape (n, cols) on `device`, in memory
    of its own, as a caller's tensor has."""
    torch = staging.torch
    if device == "cpu":
        values = numpy.fromfile(path, dtype=numpy.float32)
        return torch.from_numpy(values.reshape(n, cols))
    values = staging.buffer("points", n * cols, torch.float32)
    with open(path, "rb") as file:
        if file.readinto(values.numpy()) != values.numel() * 4:
            raise OSError("the points file is shorter than its command says")
    return values.reshape(n, cols).to(device)


def write_labels(staging: Staging, numpy: ModuleType, labels: Tensor, path: str) -> None:
    """The labels of one call as int32, written as they are when they are int32 already."""
    torch = staging.torch
    flat = labels.reshape(-1)
    if flat.is_cuda and flat.dtype == torch.int32:
        on_host = staging.buffer("labels", flat.numel(), torch.int32)
        on_host.copy_(flat)
    else:
        on_host = flat.cpu()
    on_host.numpy().astype(numpy.int32, copy=False).tofile(path)


def write_error(path: str, error: BaseException) -> None:
    Path(path).write_text(
        json.dumps({"error_type": type(error).__name__, "error_message": str(error)})
    )


def session(arguments: argparse.Namespace) -> int:
    import dbscan_torch
    import numpy
    import torch

    device = arguments.device
    staging = Staging(torch)

    def synchronize() -> None:
        if device != "cpu":
            torch.cuda.synchronize()

    def call_on(
        path: str, n: int, cols: int, eps: float, min_samples: int, output: str
    ) -> tuple[str, str]:
        """One call on the cloud of a points file, read into a tensor of its own, so a repeated
        call is never handed the tensor of the call before. The labels go to `output`. Returns
        the device and the dtype of the labels, which are dropped with the points on return."""
        points = read_points(staging, numpy, path, n, cols, device)
        labels = dbscan_torch.dbscan2d(points, eps, min_samples)
        synchronize()
        write_labels(staging, numpy, labels, output)
        return labels.device.type, str(labels.dtype)

    print("HFP READY", flush=True)
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "EXIT":
            break

        if parts[0] == "TIME" and len(parts) == 7:
            identifier, path, n, cols, eps, min_samples = parts[1:7]
            output = f"{arguments.labels}.{identifier}"
            call_on(path, int(n), int(cols), float(eps), int(min_samples), output)
            print(f"HFP DONE {identifier}", flush=True)
            continue

        if parts[0] != "EVAL" or len(parts) != 9:
            continue
        identifier, path, n, cols, eps, min_samples, repeats, threads = parts[1:9]
        output = f"{arguments.labels}.{identifier}"
        try:
            cloud = (path, int(n), int(cols), float(eps), int(min_samples))
            labels_device, labels_dtype = call_on(*cloud, f"{output}.0")
            written = 1
            for _ in range(int(repeats) - 1):
                call_on(*cloud, f"{output}.{written}")
                written += 1
            if threads != "-":
                # Restored even when a call raises: the same process serves the next axes.
                kept = torch.get_num_threads()
                try:
                    for count in threads.split(","):
                        torch.set_num_threads(int(count))
                        call_on(*cloud, f"{output}.{written}")
                        written += 1
                finally:
                    torch.set_num_threads(kept)
            print(f"HFP DONE {identifier} OK {labels_device} {labels_dtype}", flush=True)
        except Exception as error:  # noqa: BLE001  any exception is the library's answer
            write_error(f"{output}.err", error)
            print(f"HFP DONE {identifier} ERR", flush=True)
    return 0


def once(arguments: argparse.Namespace) -> int:
    import numpy
    import torch
    from dbscan_torch import dbscan2d

    staging = Staging(torch)
    points = read_points(staging, numpy, arguments.points, arguments.n, 2, arguments.device)
    try:
        labels = dbscan2d(points, arguments.eps, arguments.min_samples)
        if arguments.device != "cpu":
            torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001
        write_error(f"{arguments.labels}.err", error)
        print("HFP ERR", flush=True)
        return 0
    write_labels(staging, numpy, labels, arguments.labels)
    print("HFP DONE", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--session", metavar="LABELS")
    parser.add_argument("--once", nargs=5, metavar=("POINTS", "N", "EPS", "MIN_SAMPLES", "LABELS"))
    arguments = parser.parse_args()
    if arguments.session:
        arguments.labels = arguments.session
        return session(arguments)
    if arguments.once:
        points, n, eps, min_samples, labels = arguments.once
        arguments.points, arguments.n, arguments.labels = points, int(n), labels
        arguments.eps, arguments.min_samples = float(eps), int(min_samples)
        return once(arguments)
    parser.error("give --session or --once")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
