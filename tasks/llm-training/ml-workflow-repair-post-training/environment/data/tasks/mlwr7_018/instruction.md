Audit the DDUF archives in `/app/dduf` using the rules in `/app/SPEC.md`. Exactly one archive conforms. Find the start offset of its safetensors entry for memory mapping.

Write `/app/out/dduf_report.json` as a JSON array with two elements: the conforming archive's basename and the integer byte offset of its safetensors entry. For example, the format is `["example.dduf", 123]`. Each archive has exactly one safetensors entry.

The archives and rules are provided at the paths above.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
