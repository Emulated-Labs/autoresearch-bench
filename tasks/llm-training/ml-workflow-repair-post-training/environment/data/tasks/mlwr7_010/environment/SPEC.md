# Call scoring

For each task, read its directed node-link graph, its JSONL log in file order, and its expected answer. A graph node's `tool` is a function name and `args` is a map of required string arguments. Normalize strings by stripping leading and trailing whitespace, collapsing each run of whitespace to one ASCII space, then Unicode case-folding. Function names match exactly; argument keys match exactly; values match after normalization. Extra arguments are ignored.

A call is eligible if it occurs in an assistant message without `superseded: true`, its `function.arguments` parses as a JSON object, and a tool message with the same `tool_call_id` has a JSON-object `content` without an `error` key. Calls within one assistant message are ordered as listed. A node is satisfied by any eligible matching call; the position used for that node is its first matching call. The same call may satisfy multiple nodes. An edge is a violation only if both endpoints are satisfied and the target's first position is strictly before the source's first position.

Recall is the fraction of nodes satisfied. The final answer is the `content` of the last non-superseded assistant message with string content and no tool calls; if none exists it is empty. Success requires all nodes satisfied, zero violations, and normalized final and expected answers equal. Round recall and success rate to four decimal places using decimal round-half-even, and render each as a string with exactly four digits after the decimal point. The success rate is the fraction of tasks with success.

For example, with nodes A and B, edge A→B, and an expected answer of `done`:

- A call for A on a superseded turn followed by an eligible call for B and final `done` gives recall `0.5000`, zero violations and success false.
- An errored call for A, then eligible calls for A and B and final `DONE` gives recall `1.0000`, zero violations and success true.
- Eligible calls for B, A, then B and final `done` give recall `1.0000`, one violation and success false.
