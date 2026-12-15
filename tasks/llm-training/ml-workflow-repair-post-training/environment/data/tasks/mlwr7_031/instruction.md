Resolve the records in the Avro object container files in `/app/logs/` against `/app/reader.avsc`. A record whose selected writer union branch cannot resolve to the reader schema is rejected.

Write `/app/out/resolved.jsonl` and `/app/out/rejected.txt`. Process files in lexicographic filename order and records in file order. Each accepted record occupies one JSON line, with object keys in reader-schema field order, no spaces between JSON tokens, UTF-8 characters unescaped, and numbers rendered using Python's `repr` convention. Encode bytes as lowercase hexadecimal strings and enum values as strings. Each rejected record occupies one line `<filename>:<index>`, where the index is zero-based within that file. Both files end each line with a newline, including the last; an empty result is an empty file.

Use Avro schema resolution, including reader aliases, defaults, promotions, enum defaults and union branch selection. The embedded writer schema in each container is authoritative. The installed fastavro 1.9.7 library and Python 3 are available. Separate examples are in `/app/practice/`, with their results in `/app/SPEC.md`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
