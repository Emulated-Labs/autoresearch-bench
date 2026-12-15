Audit four learning-rate traces against the intended timm cosine schedule. Some resumed runs used the wrong scheduler step or noise seed.

Write `/app/out/noise_audit.json` as a JSON object with exactly two fields: `expected`, a list of 30 strings in epoch order formatted with Python's `%.10e`, and `first_bad_epoch`, an object mapping each run directory name to the first integer epoch whose logged learning rate differs from the intended rate, or null if none differs. Compare logged rates to the unrounded intended rate using relative tolerance 1e-9 and zero absolute tolerance.

Use one optimizer parameter group with the base learning rate and scheduler arguments in `/app/sched_args.json`, leaving all other `CosineLRScheduler` arguments at their defaults. The intended rate for epoch e is the optimizer rate immediately after `step(e)`. Epochs are 0 through 29. The traces are `/app/runs/*/summary.csv`; the scheduler source is in `/opt/scheduler` and PyTorch is available via `/usr/bin/python3`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB memory, no GPU, no internet access.
