"""Bits per byte on held-out text: how well a model still models plain language. Nothing in this
file touches a model; the model runner supplies each document's log-probability.

A document is scored as raw text, with no chat template, after the tokenizer's beginning-of-text
token when it has one. Its loss is the summed negative log-probability, in bits, of every token the
model predicts, and its size is the UTF-8 bytes of the text those tokens spell. The set's metric is
total bits over total bytes, so a long document weighs more than a short one, as in the usual
definition. Lower is better.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    text: str


@dataclass(frozen=True)
class DocumentLoss:
    """One document's share of the metric: its loss in bits and its size in bytes."""

    id: str
    bits: float
    bytes: int
    tokens: int


def load_documents(items_path: str | Path) -> list[Document]:
    """The documents in file order."""
    documents: list[Document] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        documents.append(Document(id=record["id"], text=record["text"]))
    return documents


def nats_to_bits(nats: float) -> float:
    return nats / math.log(2)


def metric(losses: list[DocumentLoss]) -> float:
    """Total bits over total bytes."""
    total_bytes = sum(loss.bytes for loss in losses)
    if total_bytes == 0:
        raise ValueError("no bytes to score")
    return sum(loss.bits for loss in losses) / total_bytes
