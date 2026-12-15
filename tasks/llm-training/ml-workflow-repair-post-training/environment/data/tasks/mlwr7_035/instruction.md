Compute per-structure Dice for paired 3D hippocampus label volumes. Prediction files may use a swapped label convention.

Write `/app/out/dice.json` as one JSON object with exactly `anterior` and `posterior` decimal strings, each with six places after the decimal point, and `worst`, an array of exactly three case IDs. A case ID is the filename without `.nii.gz`. For each structure and case, Dice is twice the intersection size divided by the sum of the mask sizes; if both masks are empty, use 1. If the shapes differ, both scores are 0. Apply a prediction sidecar's `label_map` simultaneously to its voxel values before scoring; absent sidecars mean identity. Label 1 is anterior, label 2 posterior, and background is excluded.

Average each structure's unrounded scores over all cases and round to six decimal places. Rank cases by the unrounded mean of their two scores, ascending, breaking ties lexicographically by case ID. Paired NIfTI volumes are in `/app/gt` and `/app/pred`; optional sidecars are `/app/pred/<case ID>.json`. Python, NumPy and NiBabel are available.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
