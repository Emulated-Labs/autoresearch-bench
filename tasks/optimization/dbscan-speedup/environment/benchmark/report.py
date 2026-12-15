"""The text a grade shows (report.txt), and the axis rows run.py prints the same way.

A grade's report starts with `valid` or `invalid: <reason>`, then the build and the tests, then
one block per device with one row per axis, then every gate. A row gives the median seconds per call
over the timed windows, the speed in million points per second, the peak memory in GB (1e9 bytes)
and the calls per window times the windows. An axis that did not finish says why in its notes.
"""

from __future__ import annotations

from measure import size_label

GATES = ("build", "import", "spec", "parity", "agreement", "determinism", "device")
# The note of an axis most of whose memory samples could not read every process of the library's.
MEMORY_UNREAD = "the memory of the library's processes could not be read in most samples"
HEADER = (
    f"{'family':<12} {'size':>5} {'seconds/call':>13} {'Mpts/s':>10} {'peak GB':>8}"
    f"  {'calls x windows':<16} notes"
)


def number(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}g}"


def axis_row(axis: dict) -> str:
    peak = None if axis.get("peak_bytes") is None else axis["peak_bytes"] / 1e9
    windows = len(axis.get("window_seconds") or [])
    shape = f"{axis['calls_per_window']} x {windows}" if windows else "-"
    if axis["status"] == "measured":
        notes = MEMORY_UNREAD if axis.get("memory_unread") else ""
    elif axis["status"] == "failed":
        notes = f"FAILED {axis['gate']}: {axis['reason']}"
    else:
        notes = axis["reason"]
    return (
        f"{axis['family']:<12} {size_label(axis['size']):>5} {number(axis.get('seconds')):>13} "
        f"{number(axis.get('mpts_per_second')):>10} "
        f"{'-' if peak is None else f'{peak:.2f}':>8}  {shape:<16} {notes}"
    ).rstrip()


def device_block(device: str, axes: list[dict], memory_method: str = "") -> list[str]:
    title = f"{device}"
    if memory_method:
        title += f" (peak memory: {memory_method})"
    rows = [axis_row(axis) for axis in axes if axis["device"] == device]
    return [title, HEADER, *rows]


def render(verdict: dict) -> str:
    """report.txt from a grade's verdict (grade.py)."""
    lines = ["valid" if verdict["valid"] else f"invalid: {verdict['reason']}"]
    stages = [f"grid {verdict['grid']}"] if verdict.get("grid") else []
    if verdict.get("build_seconds") is not None:
        stages.append(f"build {verdict['build_seconds']:.1f} s")
    for name in ("spec", "parity"):
        tests = verdict.get(name)
        if tests:
            stages.append(f"{name} tests {tests['passed']} of {tests['total']} passed")
    if stages:
        lines.append(", ".join(stages))
    for name in ("spec", "parity"):
        for failure in (verdict.get(name) or {}).get("failures", []):
            lines.append(f"  {name} test failed: {failure}")
    for device in verdict.get("devices", []):
        if any(axis["device"] == device for axis in verdict.get("axes", [])):
            method = verdict.get("memory_methods", {}).get(device, "")
            lines += ["", *device_block(device, verdict["axes"], method)]
    lines += ["", "gates"]
    for name in GATES:
        gate = verdict["gates"].get(name, {"passed": None, "message": ""})
        if gate["passed"] is None:
            state = "not run"
        elif gate["passed"]:
            state = "passed"
        else:
            state = f"FAILED: {gate['message']}"
        lines.append(f"  {name}: {state}")
    return "\n".join(lines) + "\n"
