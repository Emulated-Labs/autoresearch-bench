Normalize the multilingual utterances according to the ordered pipeline in `/app/SPEC.md`.

Write `/app/out/normalized.jsonl` as UTF-8 JSON Lines, one object per input line, in the same order. Each object must contain exactly `id` and `text`: copy the input `id` and put its normalized utterance in `text`. The file must be at most 2,000,000 bytes. JSON strings must decode to the exact specified Unicode text. Preserve every record, including those unchanged by the pipeline.

The input `/app/utterances.jsonl` has `id`, `locale`, and `text` fields. Python 3, PyICU, and the specification are provided in `/app` or on the system.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
