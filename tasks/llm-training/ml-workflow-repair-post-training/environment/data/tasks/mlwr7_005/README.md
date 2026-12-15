# Multilingual normalization

Normalize a multilingual utterance corpus with an ordered, locale-sensitive Unicode pipeline. The corpus consists of selected MASSIVE 1.1 utterances with added normalization-sensitive characters. The specification defines the precise transformations and their order.

A solution reads the records, applies the pipeline with Unicode normalization and locale-aware lowercase, and writes the resulting records in input order. The included solution implements this directly with Python and ICU.
