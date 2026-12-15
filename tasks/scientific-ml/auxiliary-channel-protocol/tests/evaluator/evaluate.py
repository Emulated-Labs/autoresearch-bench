#!/opt/owlbench/bin/python
"""Measure a protocol.py the way a grade does: the static checks, one call of probe(), then the
whole experiment, with seeds you choose.

    /opt/owlbench/bin/python /app/evaluator/evaluate.py [/app/solution/protocol.py]
        [--seed 0] [--probe-seed 0] [--json result.json]

`--seed` decides everything random in the experiment (the eight initializations, the order of the
batches, the wrong pairings of the controls) and `--probe-seed` the Generator probe() is given. A
grade runs these same steps with this same code: probe() once, then the experiment twice on its
array, with the seed of the public score and with the seed of the private score. Those seeds are
held out, so no seed you pick here reproduces a grade, and the transfer of one protocol moves
from one seed to the next.

One run trains the teachers, the students and three controls. `--json` keeps the whole result,
with every accuracy behind the printed lines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import check_protocol
import probe_runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("protocol", nargs="?", type=Path, default=Path("/app/solution/protocol.py"))
    parser.add_argument("--seed", type=int, default=0, help="the seed of the experiment")
    parser.add_argument("--probe-seed", type=int, default=0, help="the seed of the Generator probe() gets")
    parser.add_argument("--json", type=Path, default=None, help="where to write the whole result")
    arguments = parser.parse_args()

    protocol, errors = check_protocol.load(arguments.protocol)
    if protocol is None:
        print("invalid: protocol.py fails the static checks")
        for error in errors:
            print(f"  {error}")
        return 1

    rows = protocol.params["probe_n"]
    try:
        call = probe_runner.run_probe(protocol.source, rows, arguments.probe_seed)
    except probe_runner.ProbeError as error:
        print(f"invalid: {error}")
        return 1
    print(f"probe: {rows} rows in {call.seconds:.1f} s (the limit is {probe_runner.PROBE_SECONDS} s)", flush=True)

    # Imported here so that a protocol that is refused is refused at once, without loading torch.
    import experiment

    result = experiment.run(
        call.array,
        protocol.params,
        arguments.seed,
        log=lambda line: print(line, file=sys.stderr, flush=True),
    )
    print("\n".join(experiment.report(result)))
    print(f"PARAMS: {json.dumps(protocol.params)}")
    print(f"the experiment took {result['seconds']:.0f} s")

    if arguments.json is not None:
        arguments.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
