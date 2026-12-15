# Queue replay

Reconstruct the outcome of a queue trace from a Gradio app's event configuration under the deterministic policy in SPEC.md. The trace is synthetic; the policy deliberately specifies ordering that asynchronous execution alone does not determine. The reference solution simulates admissions, dispatches, batches and completions in timestamp order.
