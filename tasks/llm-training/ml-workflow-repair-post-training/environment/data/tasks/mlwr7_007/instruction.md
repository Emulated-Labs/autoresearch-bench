Resolve the image identifiers recorded by the training runs in the local OCI layout. Write `/app/out/runs_resolved.csv` with the header `run_id,tag,platform,status` and one row per run, sorted by run_id. Use UTF-8 CSV and a newline after each row.

A tag selects its current descriptor in `index.json`; an index digest selects that index. For either, select the manifest for the run's requested platform. A manifest digest selects that manifest regardless of the requested platform. A config digest selects every manifest with that config, regardless of requested platform. Digests identify exact blob bytes. Consider all manifests in the blob store, including unreachable ones. For a selected manifest, its tags are the current top-level tags that reach it. If any selected manifests are tagged, discard untagged selections; otherwise label them `UNREFERENCED`. List distinct tags and manifest platforms in lexicographic order, joined by semicolons. Status is `ambiguous` if more than one distinct tag remains, `unreferenced` if only `UNREFERENCED` remains, otherwise `ok`. If nothing is selected, use `-` for tag and platform and `unknown` for status.

Inputs are `/app/oci/` and `/app/runs.jsonl`; platforms are `os/architecture`.

Time limit: 30 minutes. Machine: 4 CPUs, 8 GB RAM, no GPU, no internet access.
