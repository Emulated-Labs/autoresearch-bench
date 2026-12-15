Recover the ordered class vocabularies from three exported fastai image learners without fastai.

Write `/app/out/classes.json` as one JSON array with exactly three elements, in the order of exports `a`, `b`, and `c`. Each element is an array of that learner's class-name strings in their original order. The file must be at most 10,000 bytes. For example, the format is `[["oak","elm"],["red","blue"],["sun","moon"]]`.

Read `/app/exports/a/export.pkl`, `/app/exports/b/export.pkl`, `/app/exports/c/export.pkl`, and `/app/SPEC.md`. The loader `/app/learner_reader.py`, Python, PyTorch and torchvision are provided.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
