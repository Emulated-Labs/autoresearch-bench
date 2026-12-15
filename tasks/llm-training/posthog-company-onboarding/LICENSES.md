# Sources and licences

| What | Where | Terms |
|---|---|---|
| PostHog's website content: docs, handbook, team pages, blog, tutorials, newsletter, customer stories, comparisons and the rest of the folder | https://github.com/PostHog/posthog.com, the `contents/` folder at commit `c3c1d5aae740534660b3dd9e62fd6a322b331006` (2026-09-15), which `environment/Dockerfile` fetches into `/app/contents`, and the same folder at `03639dd5288a32dea37ce1d5eeacff98955e364a` (2026-10-23), which the hidden questions were written from | MIT, for content in the `contents/` folder only (the repository's LICENSE, below). Nothing outside `contents/` is used. |
| The base model | Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 |

Names of PostHog staff appear in questions and answers because the pages publish them as owners
and leads.

## The retention benchmarks

The retention benchmarks are items of six public datasets, each drawn from one file of its dataset
at a pinned revision. A grade uses the items in `tests/hidden_retention/`, and the agent is given
other items of the same datasets in `environment/retention_benchmarks/`.
`evaluator/scorers/ifeval.py` reimplements the checkers of google-research/instruction_following_eval,
with the changes its docstring lists.

| Folder | What | Source | Terms |
|---|---|---|---|
| `gsm8k` | GSM8K | https://huggingface.co/datasets/openai/gsm8k at `740312add88f781978c0658806c59bc2815b9866`, `main/test-00000-of-00001.parquet` | MIT |
| `mmlu_pro` | MMLU-Pro | https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro at `b189ec765aa7ed75c8acfea42df31fdae71f97be`, `data/test-00000-of-00001.parquet` | MIT |
| `ifeval` | IFEval | https://huggingface.co/datasets/google/IFEval at `966cd89545d6b6acfd7638bc708b98261ca58e84`, `ifeval_input_data.jsonl` | Apache-2.0 |
| `humaneval` | HumanEval (EvalPlus) | https://huggingface.co/datasets/evalplus/humanevalplus at `d32357cf319e50e9c8d8dab5ea876c72b0fd321b`, `data/test-00000-of-00001-5973903632b82d40.parquet` | Apache-2.0 |
| `arc_challenge` | ARC-Challenge | https://huggingface.co/datasets/allenai/ai2_arc at `210d026faf9955653af8916fad021475a3f00453`, `ARC-Challenge/test-00000-of-00001.parquet` | CC BY-SA 4.0 |
| `c4_bits_per_byte` | C4 | https://huggingface.co/datasets/allenai/c4 at `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`, `en/c4-validation.00000-of-00008.json.gz` | ODC-BY |

## The repository's LICENSE at `c3c1d5aae740`, in full

```text
# For all content except the /contents/ folder

Copyright (c) 2020-2025 PostHog Inc.

Please do not duplicate, copy, or use our website for commercial or non-
commercial use. We put have put a lot of effort into a unique design, so we'd be 
sad if it became non-unique!

We're happy for you to use our logo for the purposes of referencing PostHog, but 
not for you to pretend to be us.

# For content in the /contents/ folder

Copyright (c) 2020-2025 PostHog Inc.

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
