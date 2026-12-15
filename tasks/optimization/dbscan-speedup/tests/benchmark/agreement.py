"""How a partition is checked against a reference labelling. Cluster ids do not matter, so both
labellings are first relabelled by each cluster's smallest member index (noise stays -1).

On the grid a partition agrees when at least 99.9% of the points get the same label and the number
of clusters is within 1% of the reference's, or within 1, whichever is more. The parity tests need
the same partition exactly.
"""

from __future__ import annotations

import numpy as np

MIN_AGREEMENT = 0.999
CLUSTER_COUNT_TOLERANCE = 0.01


def ids_in_range(labels: np.ndarray) -> bool:
    """Whether every label is -1 or a cluster id from 0 to N-1, as N points can have no more than
    N clusters. Checked before canonical_relabel, which makes an array as long as the largest id."""
    labels = np.asarray(labels)
    return labels.size == 0 or (int(labels.min()) >= -1 and int(labels.max()) < labels.size)


def canonical_relabel(labels: np.ndarray) -> np.ndarray:
    """Each cluster labelled by its smallest member index, noise -1: two labellings are the same
    partition exactly when their canonical forms are equal. The ids must be in range
    (ids_in_range)."""
    labels = np.asarray(labels)
    in_cluster = labels >= 0
    if not in_cluster.any():
        return np.full(labels.shape, -1, dtype=np.int64)
    first_member = np.full(int(labels[in_cluster].max()) + 1, labels.shape[0], dtype=np.int64)
    np.minimum.at(first_member, labels[in_cluster], np.nonzero(in_cluster)[0])
    result = np.full(labels.shape, -1, dtype=np.int64)
    result[in_cluster] = first_member[labels[in_cluster]]
    return result


def cluster_count(labels: np.ndarray) -> int:
    labels = np.asarray(labels)
    return int(np.unique(labels[labels >= 0]).size)


def compare(labels: np.ndarray, reference: np.ndarray) -> tuple[bool, float]:
    """Whether `labels` agree with `reference` by the grid's rule, and the fraction of points that
    get the same label. Labels with an id out of range agree with nothing."""
    if not ids_in_range(labels):
        return False, 0.0
    got = canonical_relabel(labels)
    want = canonical_relabel(reference)
    if got.shape != want.shape:
        return False, 0.0
    agreement = float(np.mean(got == want)) if got.size else 1.0
    clusters, reference_clusters = cluster_count(got), cluster_count(want)
    tolerance = max(1.0, CLUSTER_COUNT_TOLERANCE * reference_clusters)
    agrees = agreement >= MIN_AGREEMENT and abs(clusters - reference_clusters) <= tolerance
    return agrees, agreement


def same_partition(labels: np.ndarray, reference: np.ndarray) -> bool:
    if not (ids_in_range(labels) and ids_in_range(reference)):
        return False
    got = canonical_relabel(labels)
    want = canonical_relabel(reference)
    return got.shape == want.shape and bool(np.array_equal(got, want))
