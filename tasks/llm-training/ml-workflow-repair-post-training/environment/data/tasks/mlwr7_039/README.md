# Bracket attribution

This task reconstructs bracket winners and sampling attribution from two BOHB session logs. The logs originate in a small classifier tuning run; selected records were adjusted to exercise collision, failure, conditional parameter, and tie handling. The reference solution joins each session's configurations to its results, ranks the valid top-budget records, and writes the requested summaries.
