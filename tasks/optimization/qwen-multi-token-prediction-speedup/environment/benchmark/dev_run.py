"""What check.py and bench.py share: one quick run of the decoder in /app/mtpspec on the dev prompts.

It measures tokens per second over a window, peak memory (PyTorch's allocator, where a grade
samples the whole GPU through NVML), and exactness with `check_self_consistency` from
/app/mtpspec/src/mtpspec/exactness.py against a serial run of the model code in /app/mtpspec. A
grade judges tokens with the same rule from its own copy (benchmark/engine/fidelity.py), against
the starting decoder, and also checks each round's ledger. So the numbers here are directional: a
grade scores different, fixed prompts of the same genres at a 512-token window.

As in a grade, the decoder is warmed up first on the benchmark's own warm-up prompt, which is not
a dev prompt, so no prompt it is timed on has reached it before.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent  # /app/benchmark
SRC = Path("/app/mtpspec")
DEV_PROMPTS = BENCHMARK / "dev_prompts.jsonl"
HISTORY = Path("/app/bench_history.jsonl")
# The memory budget, the offered depth and the warm-up prompt are the grader's own.
CALIBRATION = json.loads((BENCHMARK / "calibration.json").read_text())
MEM_BUDGET = int(CALIBRATION["mem_budget_bytes"])
OFFERED_DEPTH = int(CALIBRATION["offered_depth"])
WARMUP_SEED = [int(token) for token in json.loads((BENCHMARK / "warmup_prompt.json").read_text())["seed"]]
WARMUP_TOKENS = 24


def _load_stack():
    sys.path.insert(0, str(SRC / "src"))
    import torch  # noqa: F401
    from mtpspec import BlockSession, TargetModel, check_self_consistency, golden_from_serial  # type: ignore
    from mtpspec.manifest import resolve_head  # type: ignore
    return torch, BlockSession, TargetModel, check_self_consistency, golden_from_serial, resolve_head


def peak_bytes(torch, device: str) -> int | None:
    if device.startswith("cuda"):
        return int(torch.cuda.max_memory_allocated())
    return None


def run(tokens: int, prompts_path: Path, label: str, check_only: bool, limit: int | None, quiet: bool) -> dict:
    torch, BlockSession, TargetModel, check_self_consistency, golden_from_serial, resolve_head = _load_stack()
    target = TargetModel()
    head, provenance = resolve_head(target, SRC)
    rows = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    BlockSession(target, head).generate(WARMUP_SEED, WARMUP_TOKENS, offered_depth=OFFERED_DEPTH)
    per, all_exact, speeds = [], True, []
    for row in rows:
        seed = target.encode(row["prompt"])
        golden, top2 = target.serial_greedy(seed, tokens, record_topk=True)
        golden_record = golden_from_serial(seed, golden, top2)
        session = BlockSession(target, head)
        if target.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        emitted, _ = session.generate(seed, tokens, offered_depth=OFFERED_DEPTH)
        if target.device.startswith("cuda"):
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        report = check_self_consistency(target, seed, emitted, golden=golden_record)
        exact = report.ok and len(emitted) >= min(tokens, len(golden))
        all_exact &= exact
        st = session.state
        proposed = st.accepted_draft_total + st.rejected_draft_total
        peak = peak_bytes(torch, target.device)
        tps = len(emitted) / max(wall, 1e-9)
        factor = 1.0 if not peak else min(1.0, MEM_BUDGET / peak)
        per.append({"name": row["name"], "exact": exact, "reason": report.reason, "near_ties": report.near_ties,
                    "tokens_per_s": round(tps, 3), "wall_s": round(wall, 3), "emitted": len(emitted),
                    "peak_bytes": peak, "mem_factor": round(factor, 4), "score": round(tps * factor, 3),
                    "rounds": st.round_count, "acceptance": round(st.accepted_draft_total / proposed, 4) if proposed else None,
                    "rollback_rounds": st.rollback_round_count})
        speeds.append(tps * factor)
        if not quiet:
            p = per[-1]
            print(f"  {p['name']:>16}: exact={p['exact']!s:5} {p['tokens_per_s']:8.2f} tok/s  acc={p['acceptance']}  "
                  f"rollbacks={p['rollback_rounds']}" + ("" if p["exact"] else f"  <- {p['reason']}"), flush=True)
    dev_score = math.exp(statistics.fmean(math.log(max(s, 1e-9)) for s in speeds)) if speeds and all_exact else 0.0
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "label": label, "tokens": tokens,
            "device": target.device, "all_exact": all_exact, "dev_score": round(dev_score, 3),
            "median_tokens_per_s": round(statistics.median(p["tokens_per_s"] for p in per), 3) if per else 0.0,
            "peak_bytes": max((p["peak_bytes"] or 0) for p in per) if per else None,
            "head_sha256": provenance.sha256, "per_prompt": per}


def log_history(summary: dict) -> None:
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, "a") as f:
        f.write(json.dumps(summary) + "\n")
