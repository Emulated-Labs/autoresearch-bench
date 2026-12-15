Replay the queue for the Gradio app using the deterministic policy in `/app/SPEC.md`. The arrival trace represents requests whose compute durations are known.

Write `/app/out/jobs.csv` with header `job_id,start_ms,end_ms,status` and one row per arrival in ascending numeric job ID order. Use integer milliseconds for start and end, status `done` for completed jobs, and `-` for both times with status `rejected` for rejected jobs. The result must match the replay policy exactly.

The app configuration is in `/app/app.py`, the trace is `/app/arrivals.csv`, and batch durations are in `/app/batch_cost.csv`. A smaller worked trace and its result are in `/app/practice/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
