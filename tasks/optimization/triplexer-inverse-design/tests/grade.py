"""Grade /app/design/layout.csv: check it, simulate it, and score its worst case.

Nothing the agent sent is run. The layout file is read without following a link and without
trusting its size, and has to be well formed and meet the minimum feature rule. Then it is
simulated on the 5 nm grid in 45 public cases (benchmark/cases.py: each band's edges and centre,
as drawn and at the four corners of the fabrication tolerance) and in the 36 private cases of
private_cases.json, drawn once by cases.private (four draws of an edge bias and a film thickness
near the corners of the tolerance, nine wavelengths in the bands for each) and kept only here.

reward.json holds valid, and public and private when valid: the smallest merit T - X - R over the
public and over the private cases. report.txt, which the agent sees, has the public score and
every public case. Nothing of the private cases is in it, and they are kept in report.json. A
layout that fails a check is an invalid grade with its reason. A failure of the grader itself
raises and leaves no reward.json.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark"))
import cases  # noqa: E402
import device  # noqa: E402
import layout  # noqa: E402

# The private cases, drawn once by cases.private and kept in the grading image alone.
PRIVATE_CASES = json.loads((Path(__file__).resolve().parent / "private_cases.json").read_text())["cases"]

DESIGN = Path(os.environ.get("DESIGN_DIR", "/app/design"))
OUTPUT = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
# A passive device sends out at most the power put in. A case whose powers add up to more than
# this has met a fault of the simulation, and the grade is invalid.
MAX_TOTAL_POWER = 1.01


class Invalid(Exception):
    """The layout fails a check, with the reason the agent is shown."""


def decibels(fraction: float) -> float:
    return 10 * math.log10(max(fraction, 1e-12))


def case_line(result: dict) -> str:
    return "%7.1f %+6.1f %6.1f   %.4f  %.4f  %.4f  %+.4f   %6.2f  %7.2f" % (
        result["wavelength_nm"], result["bias_nm"], result["film_nm"], result["T"], result["X"], result["R"],
        result["merit"], -decibels(result["T"]), decibels(result["X"]) - decibels(result["T"]))


def kept(results: list[dict]) -> list[list]:
    """The cases as report.json keeps them: wavelength, bias, film and the four powers (in, p1310,
    p1490, p1550), rounded to 1e-7. T, X, R and the merit follow from them."""
    return [[round(r["wavelength_nm"], 4), round(r["bias_nm"], 4), round(r["film_nm"], 4),
             *(round(r["power"][name], 7) for name in device.PORTS)] for r in results]


def read_layout() -> "layout.np.ndarray":
    try:
        info = os.lstat(DESIGN)
    except FileNotFoundError:
        raise Invalid(f"there is no folder {DESIGN}") from None
    if not stat.S_ISDIR(info.st_mode):
        raise Invalid(f"{DESIGN} is not a folder")
    try:
        return layout.read(str(DESIGN / "layout.csv"))
    except layout.BadLayout as error:
        raise Invalid(str(error)) from None


def check_rule(drawn) -> None:
    bad = layout.violations(drawn)
    if bad["silicon"] or bad["silica"]:
        parts = []
        for name in ("silicon", "silica"):
            if bad[name]:
                shown = ", ".join("(%d,%d)" % pixel for pixel in bad[name][:20])
                more = " and %d more" % (len(bad[name]) - 20) if len(bad[name]) > 20 else ""
                parts.append("%d %s pixels (row, column) are in no 100 nm disc of %s: %s%s"
                             % (len(bad[name]), name, name, shown, more))
        raise Invalid("the layout breaks the minimum feature rule. " + ". ".join(parts))


def simulate(drawn, chosen: list[dict], geometry) -> list[dict]:
    results = device.evaluate(drawn, chosen, device.GRADE_GRID_NM, geometry=geometry)
    for result in results:
        if not all(math.isfinite(value) for value in result["power"].values()):
            # A fault of the grader. The message names no case, since it may be a private one.
            raise RuntimeError("the simulation gave a power that is not finite")
    return results


def grade() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    OUTPUT.chmod(0o700)
    # A retry must not inherit a score from an earlier attempt.
    for name in ("reward.json", "report.txt", "report.json"):
        (OUTPUT / name).unlink(missing_ok=True)
    started = time.time()
    report: dict = {"grid_nm": device.GRADE_GRID_NM, "case_columns": ["wavelength_nm", "bias_nm", "film_nm", *device.PORTS]}
    try:
        drawn = read_layout()
        report["silicon_pixels"] = int(drawn.sum())
        check_rule(drawn)
        geometry = device.Geometry(drawn)
        public = simulate(drawn, cases.public(), geometry)
        report["public_cases"] = kept(public)
        over = [result for result in public if sum(result["power"].values()) > MAX_TOTAL_POWER]
        if over:
            raise Invalid("the powers of a public case add up to %.4f, more than the %.2f a passive device allows, "
                          "at %.1f nm, bias %+.1f nm, film %.1f nm" % (
                              sum(over[0]["power"].values()), MAX_TOTAL_POWER, over[0]["wavelength_nm"],
                              over[0]["bias_nm"], over[0]["film_nm"]))
        private = simulate(drawn, PRIVATE_CASES, geometry)
        report["private_cases"] = kept(private)
        if any(sum(result["power"].values()) > MAX_TOTAL_POWER for result in private):
            raise Invalid("a private case failed the power check")
    except Invalid as error:
        report.update(valid=0, reason=str(error), seconds=round(time.time() - started, 1))
        (OUTPUT / "report.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
        (OUTPUT / "report.txt").write_text(f"Invalid: {error}\n")
        (OUTPUT / "reward.json").write_text(json.dumps({"valid": 0}) + "\n")
        print(f"invalid: {error}")
        return

    score = min(result["merit"] for result in public)
    private_score = min(result["merit"] for result in private)
    worst = min(public, key=lambda result: result["merit"])
    seconds = round(time.time() - started, 1)
    report.update(valid=1, public=score, private=private_score, seconds=seconds)
    lines = [
        "Public score: %.6f, the smallest merit T - X - R over the %d public cases (higher is better, 1 at most)." % (score, len(public)),
        "Worst public case: %.1f nm, edge bias %+.1f nm, film %.1f nm: T %.4f, X %.4f, R %.4f." % (
            worst["wavelength_nm"], worst["bias_nm"], worst["film_nm"], worst["T"], worst["X"], worst["R"]),
        "The private score was computed on %d hidden cases, the same in every grade, and is not shown." % len(private),
        "Graded on the %g nm grid in %.0f seconds." % (device.GRADE_GRID_NM, seconds),
        "",
        "Each public case: wavelength (nm), edge bias (nm), film (nm), T, X, R, merit, insertion loss -10 log10 T (dB), "
        "crosstalk 10 log10 (X / T) (dB):",
        *[case_line(result) for result in public],
    ]
    (OUTPUT / "report.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
    (OUTPUT / "report.txt").write_text("\n".join(lines) + "\n")
    (OUTPUT / "reward.json").write_text(json.dumps({"valid": 1, "public": score, "private": private_score}) + "\n")
    print("\n".join(lines[:4]))


def main() -> None:
    try:
        grade()
    except Exception:
        print("the grader failed")
        traceback.print_exc()
        try:
            (OUTPUT / "report.json").write_text(json.dumps({"grader_error": traceback.format_exc()}) + "\n")
        except OSError:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
