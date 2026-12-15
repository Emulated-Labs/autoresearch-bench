# Sources and licences

| What | Where | Terms |
|---|---|---|
| `environment/solution/varseq/`, the gReLU library under another name, with `design_task.py` (the stub) and `oracle.py` (the scoring service's client) replaced | https://github.com/Genentech/gReLU | MIT, Copyright (c) 2024 Genentech, Inc., notice below |
| The natural sequences: `tests/held_out/natural_peaks.npy` (2,000 sequences of DeepSTARR's test set) and the agent's pool `environment/solution/varseq/_assets/seed_sequences.npy` (2,048 sequences of its training set) | DeepSTARR manuscript data, de Almeida et al., "DeepSTARR predicts enhancer activity from DNA sequence and enables the de novo design of synthetic enhancers", Nature Genetics 54, 613-624 (2022), https://doi.org/10.5281/zenodo.5502060 | CC BY 4.0 |

The library is renamed in the agent's image, so the agent is not pointed to the upstream
repository. The upstream notice, which the licence requires, is this one:

```
The MIT License (MIT)

Copyright (c) 2024 Genentech, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
