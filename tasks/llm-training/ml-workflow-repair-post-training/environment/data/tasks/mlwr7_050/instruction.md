Calculate constraint retention for the conversations in `/app/convs/*.json`. Each file is one conversation. Process turns and directives in array order before checking the final assistant reply; discard earlier replies marked `regenerated`.

Write `/app/out/retention.json` as JSON with exactly `per_type` and `conversation_strict`. `per_type` contains exactly `max_words`, `keyword`, `no_digits`, and `lowercase`. All values are fraction strings rounded to four decimal places, round-half-even.

An `add` or `replace` makes that type active with its supplied value, replacing any previous value; `revoke` removes it, and revoking an inactive type has no effect. `max_words` limits whitespace-separated words to its value. `keyword` requires its value case-insensitively, with no adjacent Unicode word characters. `no_digits` forbids Unicode decimal digits; `lowercase` requires the reply to equal its Unicode lowercase form. For each type, divide satisfied checks by applicable checks. The strict fraction is the number of conversations whose every constrained turn satisfies all active constraints divided by the number with at least one constrained turn. Ignore unconstrained turns.

Records are JSON UTF-8.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
