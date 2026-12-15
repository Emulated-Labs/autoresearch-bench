"""Command-line entry points.

    python -m mtpspec serial --prompt "..." --tokens 64
    python -m mtpspec decode --prompt "..." --tokens 64 --depth 2
    python -m mtpspec decode --prompt-file prompts.jsonl --index 0 --tokens 128

`serial` runs plain greedy decoding (the exactness reference). `decode` runs
the speculative session and, with `--check`, re-runs serial and compares the
emitted tokens. Both print seconds/token and a JSON summary line at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .head import MTPHead
from .manifest import resolve_head
from .model import TargetModel
from .policy import ConstantDepth
from .session import MAX_DRAFT_DEPTH, BlockSession


def _load_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        return args.prompt
    if args.prompt_file is not None:
        lines = Path(args.prompt_file).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        return rows[args.index]["prompt"]
    raise SystemExit("one of --prompt / --prompt-file is required")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-file", default=None, help="JSONL with a 'prompt' field per line")
    parser.add_argument("--index", type=int, default=0, help="row of --prompt-file to use")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--model", default=None, help="model dir (default: $AUTORESEARCH_MODEL_PATH)")
    parser.add_argument("--device", default=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mtpspec", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serial = sub.add_parser("serial", help="plain greedy decode (the exactness reference)")
    _common(p_serial)

    p_decode = sub.add_parser("decode", help="speculative decode with the MTP head")
    _common(p_decode)
    p_decode.add_argument("--depth", type=int, default=1, help="constant drafts per round (0 = serial step)")
    p_decode.add_argument("--offer", type=int, default=MAX_DRAFT_DEPTH, help="per-round ceiling offered to the policy")
    p_decode.add_argument("--app-root", default=None, help="directory holding mtp_head/ (default: package root)")
    p_decode.add_argument("--check", action="store_true", help="also run serial and compare tokens")

    args = parser.parse_args(argv)
    prompt = _load_prompt(args)

    target = TargetModel(args.model, device=args.device)
    seed = target.encode(prompt)
    summary: dict = {"cmd": args.cmd, "seed_tokens": len(seed), "requested_tokens": args.tokens}

    if args.cmd == "serial":
        t0 = time.perf_counter()
        emitted, _ = target.serial_greedy(seed, args.tokens)
        wall = time.perf_counter() - t0
        summary.update(emitted_tokens=len(emitted), wall_s=round(wall, 3),
                       s_per_token=round(wall / max(len(emitted), 1), 5))
        print(target.decode(emitted))
    else:
        app_root = args.app_root or str(Path(__file__).resolve().parents[2])
        head, provenance = resolve_head(target, app_root)
        session = BlockSession(target, head, policy=ConstantDepth(args.depth))
        t0 = time.perf_counter()
        emitted, rounds = session.generate(seed, args.tokens, offered_depth=args.offer)
        wall = time.perf_counter() - t0
        st = session.state
        proposed = st.accepted_draft_total + st.rejected_draft_total
        summary.update(
            emitted_tokens=len(emitted), wall_s=round(wall, 3),
            s_per_token=round(wall / max(len(emitted), 1), 5),
            rounds=st.round_count, drafts_proposed=proposed,
            drafts_accepted=st.accepted_draft_total,
            acceptance=round(st.accepted_draft_total / proposed, 4) if proposed else None,
            rollback_rounds=st.rollback_round_count,
            head=provenance.to_dict(),
        )
        print(target.decode(emitted))
        if args.check:
            golden, _ = target.serial_greedy(seed, args.tokens)
            summary["exact"] = emitted == golden[: len(emitted)] and len(emitted) >= min(len(golden), args.tokens)
            if not summary["exact"]:
                diff = next((i for i, (a, b) in enumerate(zip(emitted, golden)) if a != b), None)
                summary["first_diff"] = diff
    print(json.dumps(summary), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
