Compute the Theil benefit decomposition for three income classifiers and rank their between-group inequality.

Read `/app/data/test.csv`, `/app/preds/logistic.csv`, `/app/preds/gbm.csv`, `/app/preds/forest.csv`, `/app/thresholds.json`, and `/app/FORMULAS.md`. Join predictions to data by `row_id`; use the threshold for each model. Group rows by the pair `(sex, race)`. Apply the formulas in `/app/FORMULAS.md` to each model.

Write `/app/out/theil.json` as one JSON object with exactly `models` and `ranking`. `models` maps each model name (the prediction file's basename without `.csv`) to an object with exactly `total`, `between`, and `within`. Each value is a decimal string rounded to nearest with exactly eight digits after the decimal point. `ranking` is an array of all three names in descending order of unrounded between-group value; break ties alphabetically.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU; no internet access.
