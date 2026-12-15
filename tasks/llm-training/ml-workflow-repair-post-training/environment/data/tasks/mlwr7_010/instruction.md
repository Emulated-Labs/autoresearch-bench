Score the tool-use logs against their task dependency graphs.

Write `/app/out/dag_scores.json` as one JSON object with `tasks`, an object mapping every task ID to an object containing `recall` (a four-decimal string), `violations` (integer), and `success` (boolean), and `success_rate` (a four-decimal string). Include exactly the task IDs present in `/app/tasks`.

Use the matching and scoring rules in `/app/SPEC.md`. Graphs are node-link JSON files in `/app/tasks/<id>.json`, logs are JSONL in `/app/logs/<id>.jsonl`, and expected final answers are in `/app/answers.json` as an ID-to-string object. The installed NetworkX reads the graph format.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
