Identify every GGUF tensor whose values differ from the corresponding released safetensors weights.

Read `/app/model.gguf`, `/app/model.safetensors`, and `/app/SPEC.md`. Write `/app/bad_tensors.txt`: one GGUF tensor name per line, in GGUF file order, with no other content. For example, an output containing two names has this format (the names here are placeholders):

```text
first.name
second.name
```

Compare corresponding tensors element by element, in row-major order. A tensor is bad if any element differs exactly; otherwise it is good. All values are F32. The specification maps the names and gives a comparison example. The `tensor-dump` command described in the specification prints either input as JSON. Python, NumPy, gguf and safetensors are available.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
