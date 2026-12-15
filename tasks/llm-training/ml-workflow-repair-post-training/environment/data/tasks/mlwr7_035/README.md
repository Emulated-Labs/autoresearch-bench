# Hippocampus label reconciliation

Compute structure-level Dice from paired hippocampus labels, taking account of empty masks, label conventions and incompatible shapes. The supplied labels derive from the Vanderbilt hippocampus subset; masks and predictions were modified to exercise these cases. A solution can read the NIfTI arrays, apply each sidecar simultaneously, calculate each case's scores and aggregate them before formatting the result.
