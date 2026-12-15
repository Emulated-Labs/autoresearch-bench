Compute normalized area under the per-region-overlap curve through a false-positive-rate cap and image AUROC for two anomaly detectors.

Write `/app/out/anomaly_eval.json` as one JSON object with exactly the detector names `atlas` and `boreal`; each maps to an object with exactly `pro_auc_0.3` and `image_auroc`. Each value is a string containing the corresponding number rounded to six digits after the decimal point. Follow `/app/SPEC.md` for the metric definitions.

The corresponding grayscale images, binary masks and float32 maps are under `/app/test`, `/app/masks` and `/app/maps/<detector>`, indexed by matching filename stems. Map dimensions are in each detector's `meta.json`. `/app/practice` has the same layout for one detector; its `atlas` values are `0.405649` and `0.796875`, respectively. NumPy, SciPy and Pillow are available. The anomalib source at `/opt/anomalib` provides metric implementation context; the definitions in SPEC.md govern this calculation.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
