Reconstruct reading-order text lines from docTR word boxes; the exported block and line groups are unreliable.

Write `/app/out/lines.jsonl` as UTF-8 JSON Lines, at most 2,000,000 bytes, one object per line, with exactly the fields `page`, `column`, `line_index`, `text`, `bbox`. `page` is the integer in the input filename; `column` and `line_index` are zero-based integers; `text` is a string; `bbox` is `[left, top, right, bottom]` in integer pixels. Order records by page, then as specified in `/app/SPEC.md`. Apply every rule in that file.

The twelve exports are `/app/doctr/page_01.json` through `/app/doctr/page_12.json`; their corresponding page images are in `/app/pages/`. Some exports contain injected low-confidence detections.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
