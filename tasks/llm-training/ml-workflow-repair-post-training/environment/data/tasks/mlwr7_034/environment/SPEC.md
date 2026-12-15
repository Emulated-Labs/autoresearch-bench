# Ledger interpretation

Steps and micro-steps are zero-based. The four micro-steps of each optimizer step have backward numbers `4 * opt_step + micro`. Each hook row records its backward number, bucket index, element count and PyTorch dtype. A backward with one or more hook rows synchronized; a backward with none did not. The `no_sync` field records intent and can be wrong. Bucket layouts can change as DDP rebuilds its reducer; use each hook row's element count and dtype. `torch.float32` occupies four bytes.

A step is divergent if its final micro-step did not synchronize on at least one rank. A hook row is wasted if its backward belongs to a micro-step other than 3. Sum the bytes of all wasted rows across ranks. Only steps strictly before the step in `crash.json` count, across all ranks. The practice directory uses the same rules and its crash boundary is the first excluded step.

For `/app/practice/`, the result is `{"divergent_steps":[3,5],"wasted_bytes":131712}`.
