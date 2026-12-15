# Filter semantics

Each filter combines its present `must`, `should`, and `must_not` lists. Every `must` condition must match, at least one `should` condition must match if that list is present, and no `must_not` condition may match. A condition can itself be a filter.

A field condition with `match.value` matches that value. `match.any` matches any listed value. `match.except` matches a value outside its list. For an array field, a match condition succeeds if any element satisfies it; missing, null and empty arrays do not match. `is_empty` succeeds for a missing field, null or an empty array. The local client may include nulls in `match.except` results; use the semantics stated here.

A `range` applies its `gte` (inclusive) and `lt` (exclusive) bounds to the field. Bounds and values may be numbers or RFC 3339 timestamps.
