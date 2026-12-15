# ca1-realtime-position-decoding

The agent builds a decoder that reads a mouse's position from raw two-plane calcium imaging of
hippocampal CA1. The agent has an earlier day (day A) in full, with tracking, and only the first
five minutes of the new day (day B), without tracking. The goal is the lowest position error on the
rest of day B.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `neuroscience` `calcium-imaging` `hippocampus` `neural-decoding` `cross-session` `representational-drift` `online` `real-time` |
| **Agent budget** | 12 hours |
| **Resources** | 8 CPUs - 32 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/ca1-realtime-position-decoding --box modal                # a run
arx run tasks/scientific-ml/ca1-realtime-position-decoding --agent oracle --box modal # the reference decoder, end to end
```

## Grading

A grade streams the rest of day B, 21,750 raw frames, through the decoder. The frames go out one at
a time at 14.5 Hz, the rate at which they were recorded. The decoder runs with 4 CPUs and writes one
position in cm for each frame. Each answer is due before the next frame goes out, 69 ms later. A
grade is invalid if more than 2.5% of the answers are late, if any answer is more than 1 second
late, or if an answer is missing or malformed.

The streamed frames are scored in two stretches. The public stretch runs to minute 15 of day B. The
private stretch is the rest. Each score is the median Euclidean error in cm over the stretch's
scored frames, the ones where the tracking is reliable and the mouse moves faster than 2 cm/s. Lower
is better. A grade is also invalid if either median is below 2.5 cm, which only replaying the true
positions could reach.

The streamed frames and their positions exist only in the grader. The agent has the grader's
streaming code. It can hold back a part of day A from training and stream that part through its
decoder.

The agent can submit as often as it likes, and after each grade it sees the public score and the
stream's timing. The run is judged by the private score of the submission the agent chooses with
`choose`, or of the one with the best public score if it never chooses.

Below is the report from one grade of the reference decoder. An invalid grade starts with
`invalid:`, followed by the reasons.

```
valid
public score: 8.466 cm (the dev stretch's median error)

rules: stream ok, on_time ok, format ok, plausible ok
frames answered: 21750 of 21750
late answers: 0 (at most 543 allowed), the worst -0.0147 s past due
answer time: median 0.0124 s, 95th percentile 0.0145 s
stream: 1504.3 s
grading machine: unknown, steal fraction 0.0
```

## Licences

The recordings are from Zong et al. 2022 (NIRD Research Data Archive, DOI 10.11582/2022.00008,
CC BY 4.0). The images download them when they are built, and none of the 6.4 GB is stored in this
repository.
