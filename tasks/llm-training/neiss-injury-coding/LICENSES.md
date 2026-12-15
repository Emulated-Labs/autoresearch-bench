# Sources and licences

| What | Where | Terms |
|---|---|---|
| The NEISS Coding Manual, January 2025 (rev.1): `environment/data/coding_manual.pdf`, the PDF as published (sha256 `67c27c3fc210dcfd1a4ab0c8c46f0df7a75bee92b73e5bc20b0dc9ca9264109c`), and the deployed system prompt rebuilt from it (`tests/data/deployed_system_prompt.txt`) | https://www.cpsc.gov/s3fs-public/JANUARY-2025-NEISS-CPSC-only-Coding-Manual-Rev-1.pdf | a work of the U.S. government (Consumer Product Safety Commission): "Copyright protection under this title is not available for any work of the United States Government" (17 U.S.C. 105) |
| Case records and the hospital coders' codes, 2025: the workbook `environment/data/cases.xlsx` (with CPSC's format sheet as published) and both hidden sets in `tests/hidden_cases/` | NEISS archived annual data, https://www.cpsc.gov/cgibin/NEISSQuery/home.aspx, the 2025 annual file `neiss2025.xlsx` (sha256 `a784574c98a95175342f34d59cf19c61e73dc343e77791bf6b6564e49bbbb066`), downloaded in a browser since CPSC's site refuses scripted downloads | a work of the U.S. government (Consumer Product Safety Commission), as above |
| The base model | Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 |

`cases.xlsx` holds every case treated from January to June 2025 (194,556), with the columns
`CPSC_Case_Number`, `Treatment_Date`, `Age`, `Sex` and `Narrative_1` as CPSC's file has them, in
its row order, and no code column. The hidden sets are cases treated from July to December 2025:
618 drawn at random and 1,762 chosen to cover the codes.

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
