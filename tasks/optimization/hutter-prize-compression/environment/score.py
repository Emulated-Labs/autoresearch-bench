#!/usr/bin/env python3
"""The score of a codec: the size of its archive plus the size of its decompressor, in bytes.
Lower is better.

    python3 score.py <archive bytes> <decompressor bytes> [--corpus-bytes N]

The decompressor counts because a codec could otherwise carry the corpus inside its own program.
With --corpus-bytes the archive is of that many leading bytes of the corpus, and the size printed
is an estimate for the whole corpus.
"""

from __future__ import annotations

import argparse

CORPUS_BYTES = 25_000_000  # the first 25,000,000 bytes of enwik8


def total_bytes(archive_bytes: int, decompressor_bytes: int, corpus_bytes: int = CORPUS_BYTES) -> int:
    """The size that is scored: the archive plus the decompressor. An archive of a prefix of the
    corpus is first scaled up to the whole corpus in proportion, which makes it an estimate."""
    if corpus_bytes != CORPUS_BYTES:
        archive_bytes = round(archive_bytes * CORPUS_BYTES / corpus_bytes)
    return archive_bytes + decompressor_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive_bytes", type=int)
    parser.add_argument("decompressor_bytes", type=int)
    parser.add_argument(
        "--corpus-bytes",
        type=int,
        default=CORPUS_BYTES,
        help="how many leading bytes of the corpus the archive holds (default: all of it)",
    )
    arguments = parser.parse_args()

    total = total_bytes(arguments.archive_bytes, arguments.decompressor_bytes, arguments.corpus_bytes)
    name = "total" if arguments.corpus_bytes == CORPUS_BYTES else "estimated total"
    print(f"{name}: {total:,} bytes")


if __name__ == "__main__":
    main()
