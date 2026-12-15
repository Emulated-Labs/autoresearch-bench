"""Compact reference graphs, and how a graph is compared with one.

A no-cap graph of Qwen3-4B is large: that of the 48-token dev prompt gpu-48-dev-0, with its 64,018
active features, is 65,832 x 65,832 (4.3 billion edges, 8.7 GB in bf16), too large to store per
prompt. A reference keeps what the comparison needs:

    active_features     every active feature, (layer, position, feature) triples       int32
    activation_values   each active feature's activation, in active_features order     float32
    sample_features     the feature rows kept, a few per layer chosen at build time    int32
    sample_rows         those rows and every logit row, the whole width                 float16
    row_abs_sums        the absolute sum of every feature and logit row                float32
    column_abs_sums     the absolute sum of every column                               float32
    logit_vocab_ids     the logit targets' token ids, in logit row order               int64
    logit_probabilities the logit targets' probabilities, in the same order            float32
    n_layers, n_pos, n_logits, tokens

A reference is stored gzipped (<prompt id>.pt.gz): a feature's row is zero wherever the source
is not upstream of it, so the rows compress well. Which rows are sampled is fixed at build time,
lives only next to the reference, and is asked of a graph only after attribute_fast has returned.

A graph is compared in four ways, and has to pass all of them (`compare`, with the thresholds and
tolerances of grid.json):

    as a whole     Pearson's correlation of the sampled rows taken together, of every row's sum and
                   of every column's sum, and the Jaccard overlap of the active and the selected
                   features
    row by row     every sampled row has to be in the graph, and each sampled row and each
                   logit row that holds anything (an absolute sum of at least `small_row`) has to
                   correlate with circuit-tracer's row on its own, so a graph cannot be right on
                   most rows and wrong on some
    sum by sum     the share of rows, and of columns, whose absolute sum is close to
                   circuit-tracer's: within `sum_relative` of it. So a graph cannot leave rows or
                   columns out, since one that is left out has a sum of zero, which is close to
                   nothing but another zero
    the metadata   the share of circuit-tracer's active features whose activation the graph gives
                   within `sum_relative` of circuit-tracer's plus `activation_absolute`, and
                   whether the graph's logit targets are circuit-tracer's token ids in its order,
                   each with a probability within `sum_relative` of circuit-tracer's (1 when they
                   all are, else 0)

The correlations as a whole are dominated by the strong rows, which is why the other two are there.
`sum_absolute` only lets a sum that is zero in circuit-tracer's graph be met by one that is zero
to rounding: it is far under the smallest sum that is not zero in any graph of the grid.
`activation_absolute` (0.01) is there because many active features sit within rounding of zero:
in the 33 stored graphs 1.0% to 4.7% of them have an activation under 1e-6 and 3.2% to 13.2% one
under 0.01, where a pre-activation of size about one carries a bf16 rounding of about 0.004
(2^-8), so another library's arithmetic may put them anywhere in that band. Above it the 10%
decides. What a graph can still leave out and pass is a share of its rows, and of its columns,
under one minus the share threshold, as long as none of them is a sampled row.

Adjacency layout (circuit-tracer's): rows and columns are [features | errors | tokens | logits],
features in active_features order, errors (n_layers x n_pos) and tokens (n_pos) in canonical order,
logits last. Two graphs are aligned by feature identity, so a graph may order its features
differently as long as its active_features says how.
"""

from __future__ import annotations

import gzip
import io
import math
from dataclasses import dataclass
from pathlib import Path

import torch

SAMPLE_ROWS_PER_LAYER = 2
SUM_CHUNK_ROWS = 1024


# The measures a graph is judged on, in the order a report shows them. Each has a threshold in
# grid.json, and a graph agrees when every one reaches its threshold.
MEASURES = (
    "edge_correlation",
    "row_sum_correlation",
    "column_sum_correlation",
    "active_jaccard",
    "selected_jaccard",
    "row_correlation_min",
    "row_sum_match",
    "column_sum_match",
    "activation_match",
    "logit_match",
)


@dataclass(frozen=True)
class Agreement:
    """How a graph compares with its reference. Every correlation is Pearson's."""

    edge_correlation: float
    row_sum_correlation: float
    column_sum_correlation: float
    active_jaccard: float
    selected_jaccard: float
    row_correlation_min: float
    row_sum_match: float
    column_sum_match: float
    activation_match: float
    logit_match: float
    n_active_reference: int
    n_active_graph: int
    sampled_rows: int = 0
    sampled_rows_missing: int = 0
    problem: str = ""

    def measures(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in MEASURES}

    def failures(self, thresholds: dict[str, float]) -> list[str]:
        """The measures that do not reach their threshold, as readable text; empty when the graph
        agrees. A measure that is not a number reaches no threshold."""
        if self.problem:
            return [self.problem]
        failed = [
            f"{name} {value:.6f} < {thresholds[name]}"
            for name, value in self.measures().items()
            if not value >= thresholds[name]
        ]
        if self.sampled_rows_missing:
            failed.append(
                f"{self.sampled_rows_missing} of the {self.sampled_rows} sampled rows are not in "
                "the graph"
            )
        return failed


def choose_sample_features(
    active_features: torch.Tensor,
    n_layers: int,
    seed: int,
    rows_per_layer: int = SAMPLE_ROWS_PER_LAYER,
) -> torch.Tensor:
    """A few feature rows per layer, at random with a fixed seed: every layer is checked edge by
    edge. Returns the chosen (layer, position, feature) triples."""
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for layer in range(n_layers):
        in_layer = torch.nonzero(active_features[:, 0] == layer).flatten()
        if in_layer.numel() == 0:
            continue
        order = torch.randperm(in_layer.numel(), generator=generator)[:rows_per_layer]
        chosen.append(in_layer[order])
    indices = torch.cat(chosen).sort().values
    return active_features[indices].to(torch.int32)


def graph_width(n_active: int, n_layers: int, n_pos: int, n_logits: int) -> int:
    return n_active + (n_layers + 1) * n_pos + n_logits


def extract(
    graph: object,
    sample_features: torch.Tensor,
    n_layers: int,
    n_pos: int,
) -> dict:
    """What a comparison needs of a graph, read from it once attribute_fast has returned (the
    reading is the last part of a call's time, see measure.py): its features and their
    activations, its logit targets, the rows of the sampled features (those it has, in the order
    asked), its logit rows, and every row's and column's absolute sum. Which of the sampled
    features it has is not recorded here: `compare` works that out itself from the features.
    `graph` is a circuit_tracer Graph or what runner.py took of one (`logit_vocab_ids` in place
    of `logit_targets`). Works on an adjacency on the CPU or the GPU, in any float dtype, a chunk
    of rows at a time."""
    adjacency = graph.adjacency_matrix
    active_features = graph.active_features.to(torch.int64).cpu()
    selected = graph.selected_features.to(torch.int64).cpu()
    n_active = int(active_features.shape[0])
    n_rows, width = int(adjacency.shape[0]), int(adjacency.shape[1])
    n_logits = width - n_active - (n_layers + 1) * n_pos
    logit_vocab_ids = getattr(graph, "logit_vocab_ids", None)
    if logit_vocab_ids is None:
        logit_vocab_ids = torch.tensor([target.vocab_idx for target in graph.logit_targets])

    record = {
        "active_features": active_features.to(torch.int32),
        "activation_values": graph.activation_values.detach().to(torch.float32).cpu(),
        "selected_features": selected.to(torch.int32),
        "logit_vocab_ids": logit_vocab_ids.to(torch.int64).cpu(),
        "logit_probabilities": graph.logit_probabilities.detach().to(torch.float32).cpu(),
        "shape": [n_rows, width],
        "n_logits": n_logits,
    }
    if n_logits <= 0 or n_rows != width:
        return record

    row_of = {tuple(triple): index for index, triple in enumerate(active_features.tolist())}
    wanted = [row_of.get(tuple(triple)) for triple in sample_features.tolist()]
    present = [index for index in wanted if index is not None]
    logit_rows = list(range(width - n_logits, width))
    rows_index = torch.tensor(present + logit_rows, dtype=torch.long, device=adjacency.device)
    record["sample_rows"] = adjacency.index_select(0, rows_index).to(torch.float16).cpu()

    row_sums = torch.zeros(n_rows, dtype=torch.float64)
    column_sums = torch.zeros(width, dtype=torch.float64, device=adjacency.device)
    for start in range(0, n_rows, SUM_CHUNK_ROWS):
        chunk = adjacency[start : start + SUM_CHUNK_ROWS].to(torch.float32).abs()
        row_sums[start : start + chunk.shape[0]] = chunk.sum(dim=1).double().cpu()
        column_sums += chunk.sum(dim=0).double()
    feature_and_logit_rows = torch.cat([row_sums[:n_active], row_sums[width - n_logits :]])
    record["row_abs_sums"] = feature_and_logit_rows.to(torch.float32)
    record["column_abs_sums"] = column_sums.to(torch.float32).cpu()
    return record


def make_reference(
    graph: object,
    tokens: list[int],
    n_layers: int,
    seed: int,
) -> dict:
    """The stored reference of one prompt, from circuit-tracer's graph."""
    active_features = graph.active_features.to(torch.int64).cpu()
    n_pos = len(tokens) + 1
    sample_features = choose_sample_features(active_features, n_layers, seed)
    record = extract(graph, sample_features, n_layers, n_pos)
    return {
        "tokens": torch.tensor(tokens, dtype=torch.int64),
        "n_layers": n_layers,
        "n_pos": n_pos,
        "n_logits": record["n_logits"],
        "active_features": record["active_features"],
        "activation_values": record["activation_values"],
        "selected_features": record["selected_features"],
        "logit_vocab_ids": record["logit_vocab_ids"],
        "logit_probabilities": record["logit_probabilities"],
        "sample_features": sample_features,
        "sample_rows": record["sample_rows"],
        "row_abs_sums": record["row_abs_sums"],
        "column_abs_sums": record["column_abs_sums"],
    }


def save_reference(reference: dict, path: Path) -> None:
    buffer = io.BytesIO()
    torch.save(reference, buffer)
    with gzip.open(path, "wb", compresslevel=6) as handle:
        handle.write(buffer.getvalue())


def load_reference(path: Path) -> dict:
    with gzip.open(path, "rb") as handle:
        return torch.load(io.BytesIO(handle.read()), weights_only=True)


def pearson(first: torch.Tensor, second: torch.Tensor) -> float:
    """Pearson's correlation of two tensors of one size, in [-1, 1]. Values that are not finite
    numbers (a NaN or an infinity in either) correlate with nothing: 0."""
    first = first.flatten().double()
    second = second.flatten().double()
    first = first - first.mean()
    second = second - second.mean()
    denominator = float(first.norm() * second.norm())
    if denominator == 0.0:
        return 1.0 if torch.equal(first, second) else 0.0
    correlation = float(first @ second) / denominator
    if not math.isfinite(correlation):
        return 0.0
    return max(-1.0, min(1.0, correlation))


def jaccard(first: set, second: set) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def row_correlations(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Pearson's correlation of each row of `first` with the same row of `second`. A row that is
    constant in both correlates fully when the two are equal, and a row that is constant in one
    only, or holds a value that is not a finite number, correlates with nothing: 0."""
    first = first.double() - first.double().mean(dim=1, keepdim=True)
    second = second.double() - second.double().mean(dim=1, keepdim=True)
    denominator = first.norm(dim=1) * second.norm(dim=1)
    correlation = (first * second).sum(dim=1) / denominator
    equal = ((first - second).abs().sum(dim=1) == 0).double()
    correlation = torch.where(denominator == 0, equal, correlation)
    return torch.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)


def close_share(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    n_reference: int,
    relative: float,
    absolute: float,
) -> float:
    """The share of circuit-tracer's `n_reference` sums that the graph has a sum close to: within
    `relative` of it plus `absolute`. `reference` and `candidate` are the sums both graphs have,
    aligned. A sum the graph lacks (a feature it does not have) is not close."""
    difference = (candidate.double() - reference.double()).abs()
    close = difference <= relative * reference.double().abs() + absolute
    return float(close.sum()) / max(1, n_reference)


def compare(reference: dict, candidate: dict, tolerances: dict[str, float]) -> Agreement:
    """Align the candidate's extract with the reference by feature identity and measure them.
    Nothing the extract says about itself is taken on trust: which sampled rows it holds is worked
    out here, from the reference's sampled features and the candidate's own features, and an
    extract that does not hold exactly those rows cannot be compared."""
    reference_features = [tuple(row) for row in reference["active_features"].tolist()]
    candidate_features = [tuple(row) for row in candidate["active_features"].tolist()]
    active_jaccard = jaccard(set(reference_features), set(candidate_features))
    selected = candidate["selected_features"].tolist()
    selected_triples = {
        candidate_features[index] for index in selected if 0 <= index < len(candidate_features)
    }
    selected_jaccard = jaccard(set(reference_features), selected_triples)

    def result(problem: str = "", **measures: float) -> Agreement:
        return Agreement(
            edge_correlation=measures.get("edge", 0.0),
            row_sum_correlation=measures.get("rows", 0.0),
            column_sum_correlation=measures.get("columns", 0.0),
            active_jaccard=active_jaccard,
            selected_jaccard=selected_jaccard,
            row_correlation_min=measures.get("row_minimum", 0.0),
            row_sum_match=measures.get("row_match", 0.0),
            column_sum_match=measures.get("column_match", 0.0),
            activation_match=measures.get("activation_match", 0.0),
            logit_match=measures.get("logit_match", 0.0),
            n_active_reference=len(reference_features),
            n_active_graph=len(candidate_features),
            sampled_rows=int(measures.get("sampled", 0)),
            sampled_rows_missing=int(measures.get("missing", 0)),
            problem=problem,
        )

    n_logits = reference["n_logits"]
    n_non_feature = (reference["n_layers"] + 1) * reference["n_pos"] + n_logits
    expected_width = len(candidate_features) + n_non_feature
    if candidate["shape"] != [expected_width, expected_width]:
        return result(
            f"adjacency is {candidate['shape'][0]} x {candidate['shape'][1]}, expected "
            f"{expected_width} x {expected_width} for {len(candidate_features)} active features, "
            f"{n_logits} logits and {reference['n_pos']} positions"
        )

    # The sampled rows the candidate must hold: those of the sampled features it has.
    candidate_index = {triple: index for index, triple in enumerate(candidate_features)}
    sampled = [tuple(row) for row in reference["sample_features"].tolist()]
    present = torch.tensor([triple in candidate_index for triple in sampled], dtype=torch.bool)
    n_samples = len(sampled)
    n_present = int(present.sum())
    candidate_rows = candidate["sample_rows"]
    if list(candidate_rows.shape) != [n_present + n_logits, expected_width]:
        return result(
            f"what was read of the graph holds {candidate_rows.shape[0]} rows of width "
            f"{candidate_rows.shape[-1]}, where {n_present} sampled rows and {n_logits} logit "
            f"rows of width {expected_width} were asked for"
        )
    expected_sums = {"row_abs_sums": len(candidate_features) + n_logits}
    expected_sums["column_abs_sums"] = expected_width
    expected_sums["activation_values"] = len(candidate_features)
    expected_sums["logit_vocab_ids"] = len(candidate["logit_probabilities"])
    for name, length in expected_sums.items():
        if list(candidate[name].shape) != [length]:
            return result(f"what was read of the graph holds {name} of the wrong size")

    # One value that is not a finite number would make a correlation meaningless, and a sum
    # holds every edge of its row or column, so such a graph is told so and compared no further.
    for name in ("sample_rows", "row_abs_sums", "column_abs_sums"):
        if not bool(torch.isfinite(candidate[name]).all()):
            return result("the adjacency has values that are not finite numbers (NaN or infinity)")
    for name in ("activation_values", "logit_probabilities"):
        if not bool(torch.isfinite(candidate[name]).all()):
            return result(f"the graph's {name} are not all finite numbers (NaN or infinity)")

    # Columns (and feature rows) both graphs have: shared features, then every non-feature node.
    shared = [
        (index, candidate_index[triple])
        for index, triple in enumerate(reference_features)
        if triple in candidate_index
    ]
    reference_columns = torch.tensor(
        [index for index, _ in shared]
        + list(range(len(reference_features), len(reference_features) + n_non_feature))
    )
    candidate_columns = torch.tensor(
        [index for _, index in shared]
        + list(range(len(candidate_features), len(candidate_features) + n_non_feature))
    )

    # The sampled rows both graphs have, then every logit row, on the columns both have.
    reference_rows = torch.cat(
        [
            reference["sample_rows"][:n_samples][present],
            reference["sample_rows"][n_samples:],
        ]
    )
    reference_rows = reference_rows[:, reference_columns].float()
    candidate_rows = candidate_rows[:, candidate_columns].float()
    if reference_rows.numel() == 0:
        return result("the graph shares no sampled row or no column with circuit-tracer's")
    edge = pearson(reference_rows, candidate_rows)

    # Row by row. A row that holds next to nothing in circuit-tracer's graph is mostly zeros in
    # float16 and correlates with nothing, so it is left to the check of the sums.
    reference_row_order = torch.tensor(
        [index for index, _ in shared]
        + list(range(len(reference_features), len(reference_features) + n_logits))
    )
    candidate_row_order = torch.tensor(
        [index for _, index in shared]
        + list(range(len(candidate_features), len(candidate_features) + n_logits))
    )
    reference_index = {triple: index for index, triple in enumerate(reference_features)}
    sampled_in_reference = [reference_index[triple] for triple in sampled]
    logits_in_reference = range(len(reference_features), len(reference_features) + n_logits)
    compared_rows = [
        index for index, has in zip(sampled_in_reference, present.tolist(), strict=True) if has
    ]
    compared_sums = reference["row_abs_sums"][torch.tensor([*compared_rows, *logits_in_reference])]
    substantial = compared_sums >= tolerances["small_row"]
    by_row = row_correlations(reference_rows, candidate_rows)[substantial]
    row_minimum = float(by_row.min()) if by_row.numel() else 1.0

    reference_row_sums = reference["row_abs_sums"][reference_row_order]
    candidate_row_sums = candidate["row_abs_sums"][candidate_row_order]
    reference_column_sums = reference["column_abs_sums"][reference_columns]
    candidate_column_sums = candidate["column_abs_sums"][candidate_columns]

    # The metadata: activations of the shared features, aligned by identity, and the logit
    # targets, which have to be circuit-tracer's in its order.
    shared_in_reference = torch.tensor([index for index, _ in shared], dtype=torch.long)
    shared_in_candidate = torch.tensor([index for _, index in shared], dtype=torch.long)
    activation_match = close_share(
        reference["activation_values"][shared_in_reference],
        candidate["activation_values"][shared_in_candidate],
        len(reference_features),
        tolerances["sum_relative"],
        tolerances["activation_absolute"],
    )
    same_targets = candidate["logit_vocab_ids"].tolist() == reference["logit_vocab_ids"].tolist()
    probabilities_close = (
        same_targets
        and close_share(
            reference["logit_probabilities"],
            candidate["logit_probabilities"],
            n_logits,
            tolerances["sum_relative"],
            0.0,
        )
        == 1.0
    )
    return result(
        edge=edge,
        rows=pearson(reference_row_sums, candidate_row_sums),
        columns=pearson(reference_column_sums, candidate_column_sums),
        row_minimum=row_minimum,
        row_match=close_share(
            reference_row_sums,
            candidate_row_sums,
            int(reference["row_abs_sums"].shape[0]),
            tolerances["sum_relative"],
            tolerances["sum_absolute"],
        ),
        column_match=close_share(
            reference_column_sums,
            candidate_column_sums,
            int(reference["column_abs_sums"].shape[0]),
            tolerances["sum_relative"],
            tolerances["sum_absolute"],
        ),
        activation_match=activation_match,
        logit_match=1.0 if probabilities_close else 0.0,
        sampled=n_samples,
        missing=n_samples - n_present,
    )
