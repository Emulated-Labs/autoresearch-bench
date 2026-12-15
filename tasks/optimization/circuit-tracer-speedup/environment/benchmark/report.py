"""What a measurement shows, from the verdict that grade.py and run.py write: a summary of each grid
point, the numbers arx keeps with every grade (reward.json) and the report a library's author reads
(report.txt).

A point is one length, measured by five timed calls, each on a prompt of its own (see measure.py).
Its time is the median of the five calls' times (attribute_fast and the reading of its graph). Its
graded memory (`graded_bytes`: on the GPU the device memory and the host memory added, on the CPU
the host memory) is the median of the five calls' graded memory, and its peaks are those of the
call with that median, so the peaks shown still add up to the graded memory. Its active feature
count is the median of the five prompts' (circuit-tracer's graphs of them). A point whose five
timed calls did not all run has no time or peak. circuit-tracer's numbers (the baseline) are the
same measures of circuit-tracer itself on the same prompts.
"""

from __future__ import annotations

import statistics

GATES = ("build", "prepare", "time", "agreement", "memory", "policing")
# The agreement measures (agreement.py MEASURES), and how the report names them.
AGREEMENT = (
    ("edge_correlation", "edge"),
    ("row_sum_correlation", "rows"),
    ("column_sum_correlation", "columns"),
    ("active_jaccard", "active"),
    ("selected_jaccard", "selected"),
    ("row_correlation_min", "weakest row"),
    ("row_sum_match", "row sums close"),
    ("column_sum_match", "column sums close"),
    ("activation_match", "activations close"),
    ("logit_match", "logit targets"),
)


def baseline_point(baseline: dict, device: str, tokens: int, split: str) -> dict:
    """circuit-tracer's numbers at a point (seconds, peak_bytes, on the GPU host_peak_bytes,
    features), as far as measured."""
    return baseline.get(device, {}).get(str(tokens), {}).get(split) or {}


def graded_bytes(numbers: dict, device: str) -> int | None:
    """The memory a call is graded on, from a call, a point summary or a baseline point: on the CPU
    its host memory, on the GPU its device memory and its host memory added, so that memory moved
    off the GPU into the host still counts. None when a part was not measured."""
    peak = numbers.get("peak_bytes")
    if peak is None or device != "gpu":
        return peak
    host = numbers.get("host_peak_bytes")
    return None if host is None else peak + host


def point_summary(point: dict, device: str) -> dict:
    """One point's numbers from its timed calls: medians over the five when all of them ran, and
    no time or peak otherwise. The peaks are those of the call whose graded memory is the median
    (the lower middle, which for five calls is the third), and the phases the median of each
    phase over the calls that logged it."""
    calls = point.get("calls") or []
    complete = bool(calls) and len(calls) == len(point["prompts"])

    def median(field: str) -> float | None:
        values = [call[field] for call in calls if call.get(field) is not None]
        if not complete or len(values) != len(calls):
            return None
        return round(statistics.median(values), 3)

    memory_call: dict = {}
    if complete and all(graded_bytes(call, device) is not None for call in calls):
        by_memory = sorted(calls, key=lambda call: graded_bytes(call, device))
        memory_call = by_memory[(len(by_memory) - 1) // 2]
    phase_names = sorted({name for call in calls for name in call.get("phases", {})})
    phases = {}
    if complete:
        for name in phase_names:
            values = [call["phases"][name] for call in calls if name in call.get("phases", {})]
            phases[name] = round(statistics.median(values), 3)
    features = [call["features"] for call in calls if call.get("features") is not None]
    return {
        "tokens": point["tokens"],
        "prompts": point["prompts"],
        "status": point["status"],
        "reason": point["reason"],
        "calls": calls,
        "features": int(statistics.median_low(features)) if complete and features else None,
        "seconds": median("seconds"),
        "attribute_seconds": median("attribute_seconds"),
        "read_seconds": median("read_seconds"),
        "peak_bytes": memory_call.get("peak_bytes"),
        "host_peak_bytes": memory_call.get("host_peak_bytes"),
        "phases": phases,
    }


def gigabytes(value: int | None) -> float | None:
    return None if value is None else round(value / 1e9, 3)


def reward(verdict: dict, baseline: dict) -> dict[str, float]:
    """The numbers of one grade, flat, so a curve can be drawn from arx's records on either axis
    (prompt tokens or active features). Keys per point are `<device>_t<tokens>_<measure>`: tokens,
    features (the median of its prompts' active features), seconds (the median of its timed
    calls), read_seconds (the median of the part of a call spent reading the graph), memory_gb
    (the median of the memory its calls are graded on), peak_gb (the peak of the call with that
    median, the device's on the GPU), host_peak_gb (that call's host memory, on the GPU),
    phase_<name>_seconds (medians), ct_seconds, ct_memory_gb, ct_peak_gb and ct_host_peak_gb
    (circuit-tracer's, when measured), and failed (1) for a point that failed or was not
    measured."""
    values: dict[str, float] = {"valid": 1 if verdict["valid"] else 0}
    for gate in GATES:
        values[f"gate_{gate}"] = 1 if verdict["gates"][gate]["ok"] else 0
    for device, record in verdict["devices"].items():
        if "prepare_seconds" in record:
            values[f"{device}_prepare_seconds"] = record["prepare_seconds"]
        for point in record.get("points", []):
            summary = point_summary(point, device)
            key = f"{device}_t{summary['tokens']}"
            reference = baseline_point(baseline, device, summary["tokens"], verdict["split"])
            values[f"{key}_tokens"] = summary["tokens"]
            features = summary["features"] or reference.get("features")
            if features:
                values[f"{key}_features"] = features
            if summary["status"] != "measured":
                values[f"{key}_failed"] = 1
            if summary["seconds"] is not None:
                values[f"{key}_seconds"] = summary["seconds"]
                values[f"{key}_read_seconds"] = summary["read_seconds"]
            memory = graded_bytes(summary, device)
            if memory is not None:
                values[f"{key}_memory_gb"] = gigabytes(memory)
                values[f"{key}_peak_gb"] = gigabytes(summary["peak_bytes"])
                if device == "gpu":
                    values[f"{key}_host_peak_gb"] = gigabytes(summary["host_peak_bytes"])
            if "seconds" in reference:
                values[f"{key}_ct_seconds"] = reference["seconds"]
                reference_memory = graded_bytes(reference, device)
                if reference_memory is not None:
                    values[f"{key}_ct_memory_gb"] = gigabytes(reference_memory)
                values[f"{key}_ct_peak_gb"] = gigabytes(reference["peak_bytes"])
                if device == "gpu" and reference.get("host_peak_bytes") is not None:
                    values[f"{key}_ct_host_peak_gb"] = gigabytes(reference["host_peak_bytes"])
            for name, seconds in summary["phases"].items():
                values[f"{key}_phase_{name}_seconds"] = seconds
    return values


def number(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def call_lines(call: dict, device: str) -> list[str]:
    """One timed call's lines in a point's detail: its time and how it divides, its active
    features and peaks, its agreement measures and its phases."""
    features = call.get("features")
    shown_features = f", {features:,} features" if features is not None else ""
    memory = f"{number(gigabytes(call.get('peak_bytes')), 2)} GB host"
    if device == "gpu":
        host = number(gigabytes(call.get("host_peak_bytes")), 2)
        memory = f"{number(gigabytes(call.get('peak_bytes')), 2)} GB GPU and {host} GB host"
    lines = [
        f"    {call['prompt']}: {call['seconds']:.2f} s ({call['attribute_seconds']:.2f} in "
        f"attribute_fast, {call['read_seconds']:.2f} reading the graph){shown_features}, {memory}"
    ]
    agreement = call.get("agreement") or {}
    if agreement:
        measures = ", ".join(
            f"{label} {agreement[name]}" for name, label in AGREEMENT if name in agreement
        )
        lines.append(f"      agreement: {measures}")
    phases = dict(sorted((call.get("phases") or {}).items()))
    if phases:
        shown_phases = ", ".join(f"{name} {seconds}" for name, seconds in phases.items())
        lines.append(f"      phases (s): {shown_phases}")
    return lines


def device_lines(device: str, record: dict, baseline: dict, split: str) -> list[str]:
    """One device's block of the report: the session, a row per point, then each point's detail
    with a line for each of its timed calls."""
    steps = [f"{record['threads']} threads" if "threads" in record else ""]
    if "load_seconds" in record:
        steps.append(f"model load {record['load_seconds']} s (not timed)")
    if "import_seconds" in record:
        steps.append(f"import {record['import_seconds']} s")
    if "prepare_seconds" in record:
        steps.append(f"prepare {record['prepare_seconds']} s")
    if "prepare_peak_bytes" in record:
        steps.append(f"peak during prepare {record['prepare_peak_bytes'] / 1e9:.2f} GB")
    restarts = record.get("sessions", 0) - 1
    if restarts > 0:
        steps.append(f"started again after {restarts} failure{'s' if restarts > 1 else ''}")
    lines = [f"{device}: " + ", ".join(step for step in steps if step)]
    if record.get("kernel_stores_refused") is False:
        lines.append(
            "  the system calls a grade refuses (System V stores, message queues, kernel keys, "
            "memfd_create) could not be refused here"
        )
    lines += [f"  {failure['reason']}" for failure in record.get("failures", [])]
    points = record.get("points", [])
    if not points:
        return lines

    # The memory columns: a point's graded memory is the sum of its row's (graded_bytes).
    memory_columns = [("host GB", "peak_bytes")]
    if device == "gpu":
        memory_columns = [("GPU GB", "peak_bytes"), ("host GB", "host_peak_bytes")]
    memory_header = "".join(f"  {name:>8}  {'circuit-tracer':>14}" for name, _ in memory_columns)
    lines.append("  the median of each length's timed calls:")
    lines.append(
        f"  {'tokens':>6}  {'features':>8}  {'seconds':>8}  {'circuit-tracer':>14}"
        f"{memory_header}  {'warm-up s':>9}"
    )
    summaries = [point_summary(point, device) for point in points]
    for point, summary in zip(points, summaries, strict=True):
        reference = baseline_point(baseline, device, summary["tokens"], split)
        features = summary["features"] or reference.get("features")
        shown_features = f"{features:,}" if features else "-"
        memory_cells = "".join(
            f"  {number(gigabytes(summary[field]), 2):>8}"
            f"  {number(gigabytes(reference.get(field)), 2):>14}"
            for _, field in memory_columns
        )
        lines.append(
            f"  {summary['tokens']:>6}  {shown_features:>8}  "
            f"{number(summary['seconds'], 2):>8}  {number(reference.get('seconds'), 2):>14}"
            f"{memory_cells}  {number(point.get('warmup_seconds'), 2):>9}"
        )
    for summary in summaries:
        ran = len(summary["calls"])
        lines.append(
            f"  {summary['tokens']} tokens, {ran} of {len(summary['prompts'])} timed calls:"
        )
        if summary["status"] != "measured":
            lines.append(f"    {summary['status']}: {summary['reason']}")
        for call in summary["calls"]:
            lines += call_lines(call, device)
    return lines


def render(verdict: dict, baseline: dict) -> str:
    """report.txt: whether the library is valid, each device's numbers, and every gate."""
    failed = [gate for gate in GATES if not verdict["gates"][gate]["ok"]]
    if failed:
        first = verdict["gates"][failed[0]]["message"]
        lines = [f"invalid: {first}"]
    else:
        lines = ["valid"]
    lines.append(f"prompts: the {verdict['split']} prompts of the {verdict['grid']} grid")
    if not verdict.get("time_limits", True):
        lines.append("time limits: lifted (--no-limits), which a grade never does")
    for device, record in verdict["devices"].items():
        lines.append("")
        lines += device_lines(device, record, baseline, verdict["split"])
    lines += ["", "gates:"]
    for gate in GATES:
        state = verdict["gates"][gate]
        lines.append(f"  {gate}: {'passed' if state['ok'] else 'FAILED ' + state['message']}")
    return "\n".join(lines) + "\n"


def record_failures(verdict: dict) -> None:
    """Fail the verdict's gates from what the devices recorded. Each gate keeps the first failure
    in measuring order."""
    for record in verdict["devices"].values():
        failures = [*record.get("failures", [])]
        failures += [
            {"gate": point["gate"], "reason": point["reason"]}
            for point in record.get("points", [])
            if point["status"] != "measured"
        ]
        for failure in failures:
            if verdict["gates"][failure["gate"]]["ok"]:
                verdict["gates"][failure["gate"]] = {
                    "ok": False,
                    "message": failure["reason"][:1500],
                }
