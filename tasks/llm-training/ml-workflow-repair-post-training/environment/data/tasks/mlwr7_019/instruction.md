Reconstruct the full-ranking metrics for two recommenders after masking each user's history.

Write `/app/out/fullsort.json` as one JSON object with keys `BPR` and `ItemKNN`. Each value is an object with keys `recall@10`, `ndcg@10`, and `mrr@10`, whose values are strings formatted to exactly six decimal places. Use the rankings in `/app/topk/BPR.csv` and `/app/topk/ItemKNN.csv`, the interactions in `/app/dataset/shop.inter`, and the settings in `/app/config.yaml`. Follow the calculation in `/app/METRICS.md`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
