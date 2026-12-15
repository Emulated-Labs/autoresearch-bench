# Region overlap at a false-positive cap

Calculate a truncated, normalized region-overlap area and an image-ranking statistic from texture masks and detector maps. The input maps are deterministic synthetic fixtures; their scores are not outputs of trained models. The task includes the anomalib source as context for anomaly-detection metrics. A solution must group tied thresholds, count 8-connected regions equally, resize maps and integrate at the cap, then write the requested JSON.
