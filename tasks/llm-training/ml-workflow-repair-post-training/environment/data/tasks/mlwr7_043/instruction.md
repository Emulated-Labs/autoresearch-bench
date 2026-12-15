Find the successful jobs in a wine-model sweep recorded by submitit.

Write `/app/out/ledger.json` as one UTF-8 JSON array of job ID strings, for example `["123", "456"]`. Include only jobs whose result status is `success`; omit jobs with an error or no result. Order the IDs by each job's numeric `lr`, then numeric `max_depth`, from its submitted configuration, both ascending.

Read `/app/SPEC.md` and the pickle files in `/app/submitit_logs/`. The callable module `/app/model.py` and submitit are available for reading the pickles.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
