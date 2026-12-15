# hutter-prize-compression

The agent builds a lossless compressor for one corpus, the first 25,000,000 bytes of enwik8. enwik8
is the first 100 MB of a 2006 dump of English Wikipedia. It was the Hutter Prize corpus until 2020.
The goal is the smallest archive and decompressor together.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `systems` `compression` `enwik8` `cpu` |
| **Agent budget** | 12 hours |
| **Resources** | 4 CPUs - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/hutter-prize-compression --box modal                # a run
arx run tasks/optimization/hutter-prize-compression --agent oracle --box modal # the reference compressor, end to end
```

## Grading

The agent submits a source folder whose `build.sh` builds two programs, `compress` and
`decompress`. The grader builds the folder, runs `compress` on the corpus and `decompress` on the
archive, and compares the output with the corpus byte for byte. Each program has 90 minutes on one
CPU and 10 GiB of memory. If the build fails, the output differs or a program goes over these
limits, the grade is invalid.

The agent has to write the compressor itself. The grader scans the source for existing compression
tools and libraries. It also checks that each executable asks for no shared library other than the
C and C++ runtime. If either finds anything, the grade is invalid.

The score is the size of the archive plus the size of the `decompress` executable, in bytes, and
lower is better. The decompressor counts because it could otherwise carry the corpus inside itself.
For the same reason `decompress` runs in a new folder that holds only the decompressor and the
archive, after everything `compress` left is removed.

Nothing is held out. The corpus the agent has is the corpus that is graded, so the public and
private scores are the same number. The agent can also call `quick`, which runs the same grade on a
prefix of the corpus and scales the archive size up in proportion. Its result is an estimate and
does not count as a grade.

The agent can submit as often as it likes, and after each grade it sees the score. The run is
judged by the submission the agent chooses with `choose`, or by the valid one with the lowest score
if it never chooses.

Below is the report from one grade of the reference compressor, which uses context mixing. An
invalid grade starts with `invalid:`, followed by the reason.

```
valid
total: 6,143,367 bytes (archive 6,126,559, decompressor 16,808)
compress: 26.4 s, peak memory 395,528 KB, memory read 53 times, at most 0.5 s apart
decompress: 30.3 s, peak memory 395,568 KB, memory read 61 times, at most 0.5 s apart
disk used: 24,428 KB (for each program, the larger of the largest drop in free space the monitor saw and the drop when it had ended)
```
