Compute margin F1 and annotator-averaged segment covering for three change-point detection settings over the supplied series.

Write `/app/out/cpd.json` as one JSON object keyed by the three detection file stems. Each value must be an object with exactly `mean_f1` and `mean_covering`, both strings formatted to four digits after the decimal point. Use the definitions in `/app/SPEC.md`; round each mean to four decimal places, with ties to even. Average over all series in `/app/series/` only; omit the practice series from the output. Include no other keys or values.

The input consists of `/app/series/<id>.csv`, `/app/annotations.json`, and `/app/detections/<setting>.json`. Three additional series and their annotations and detections are in `/app/practice/`; NumPy is installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
