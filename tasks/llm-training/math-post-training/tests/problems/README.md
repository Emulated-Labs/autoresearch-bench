# The problems a checkpoint is decoded on

500 Level 5 problems of the MATH test set (Hendrycks et al., MIT licence), none of them in
MATH-500, word for word, in two parts that share no problem:

| Part | Problems | What a grade does with it |
|---|---|---|
| `public` | 250 | its accuracy is the public score, which the agent sees |
| `private` | 250 | its accuracy is the private score, which the agent never sees |

Each part is a folder with `items.jsonl` (`id`, `category`, `problem`, `subject`, `level`,
`source_id`) and `answers.jsonl` (`id`, `answer`). `grade.py` decodes both under one engine load,
`public` first, and refuses to grade unless each part holds 250 problems and no problem is in
both. Neither part is in the agent's image.

`evaluator/benchmark/sources.json` has the provenance of the set, its licence and how the answers
are compared.

**Where the problems come from.** The MATH test set as `EleutherAI/hendrycks_math` publishes it at
revision `21a5633873b6a120296cce3e2df9d5550074f4a3` (MIT), the file
`<subject>/test-00000-of-00001.parquet` of each of the seven subjects: 5000 problems, 1324 of them
at Level 5. The 134 Level 5 problems that are in MATH-500 (`HuggingFaceH4/MATH-500` at revision
`6e4ed1a2`, matched by problem text with whitespace collapsed) are left out, which leaves 1190,
every one with a boxed answer in its reference solution. An id is `l5_<subject>_<row>`, the row
being the problem's row in its subject's test file, and `source_id` names the same row.

**How the 500 were chosen.** In proportion to each subject's share of the 1190, rounded down, with
the problems left over going to the subjects with the largest remainders. Inside each subject the
problems were put in order of the SHA-256 of the text `math-exam-l5-v1` followed by the
problem's id, and the first ones taken. The gold answer is the content of the last `\boxed{}` of
the problem's reference solution, read with `extract_boxed` of `evaluator/benchmark/benchmark.py`.
On the 500 problems of MATH-500 that rule gives the answer MATH-500 publishes, the same string
every time.

**Why two parts.** The agent can submit as often as it likes and sees only the public score, so a
public score picked from many is partly luck. The private score of the submission that counts was
not chosen by looking at it, because it is measured on other problems.

**How the split was made.** Inside each pair of subject and level (seven pairs, since every
problem is at Level 5), the problems were put in order of the SHA-256 of their ids and dealt
alternately to the two parts. A pair with an odd number of problems has one left over. It went to
the part that so far held fewer problems of that level, then fewer of that subject, then fewer in
all, and to `public` when the parts were level on all three, with the pairs taken in order of
subject and then level. Inside a part the problems keep the order of their ids. The rule reads
nothing but each problem's id, subject and level, so the split can be made again and compared
with these files.

| Subject | Public | Private |
|---|---|---|
| algebra | 58 | 58 |
| counting_and_probability | 24 | 23 |
| geometry | 25 | 25 |
| intermediate_algebra | 51 | 51 |
| number_theory | 30 | 30 |
| prealgebra | 36 | 37 |
| precalculus | 26 | 26 |

Every problem is at Level 5, so a grade's breakdown by level has one row.

Until this set, the graded problems were MATH-500 (`HuggingFaceH4/MATH-500` at revision
`6e4ed1a2`), split by the same rule. The task's README has the scores on both.
