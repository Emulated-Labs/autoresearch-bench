"""Check and simulate a layout the way a grade does.

    python3 /app/benchmark/measure.py [LAYOUT] [--grid NM] [--case WAVELENGTH,BIAS,FILM ...] [--workers N]

LAYOUT defaults to /app/design/layout.csv. Without --case it simulates the 45 public cases and
prints the public score, as a grade does on its 5 nm grid.
--grid 10 is faster and less accurate. Each --case is one wavelength (nm), edge bias (nm)
and film thickness (nm) to simulate instead, for example --case 1550,-10,214.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: E402
import device  # noqa: E402
import layout  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("layout", nargs="?", default="/app/design/layout.csv")
    parser.add_argument("--grid", type=float, default=device.GRADE_GRID_NM, help="the simulation grid in nm (5, 10 or 2.5)")
    parser.add_argument("--case", action="append", default=[], help="WAVELENGTH,BIAS,FILM in nm, repeatable")
    parser.add_argument("--workers", type=int, default=2, help="cases simulated at once (default 2)")
    args = parser.parse_args()
    try:
        drawn = layout.read(args.layout)
    except layout.BadLayout as error:
        print(f"invalid: {error}")
        return 1
    bad = layout.violations(drawn)
    for name in ("silicon", "silica"):
        shown = ", ".join("(%d,%d)" % pixel for pixel in bad[name][:20])
        print(f"minimum feature rule, {name}: " + (f"{len(bad[name])} pixels in no 100 nm disc: {shown}" if bad[name] else "pass"))
    chosen = cases.public()
    if args.case:
        chosen = []
        for text in args.case:
            wavelength, bias, film = (float(value) for value in text.split(","))
            chosen.append(dict(wavelength_nm=wavelength, bias_nm=bias, film_nm=film))
    started = time.time()
    results = device.evaluate(drawn, chosen, args.grid, workers=args.workers)
    print("wavelength  bias   film        T       X       R    merit")
    for result in results:
        print("%7.2f %+7.2f %6.2f   %.4f  %.4f  %.4f  %+.4f" % (
            result["wavelength_nm"], result["bias_nm"], result["film_nm"], result["T"], result["X"], result["R"], result["merit"]))
    worst = min(results, key=lambda result: result["merit"])
    what = "public score" if not args.case else "smallest merit"
    print("%s %.6f on the %g nm grid (worst at %.2f nm, bias %+.2f nm, film %.2f nm), %.0f seconds" % (
        what, worst["merit"], args.grid, worst["wavelength_nm"], worst["bias_nm"], worst["film_nm"], time.time() - started))
    if bad["silicon"] or bad["silica"]:
        print("the layout breaks the minimum feature rule, so a grade of it is invalid")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
