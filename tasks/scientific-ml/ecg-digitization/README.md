# ecg-digitization

The agent recovers the twelve voltage traces of a 12-lead ECG, in millivolts, from one image of its
printed page. The images are renders, scans and phone photos, some of stained, damaged or
mold-degraded paper. The agent trains on records that come with their signals and nine images each,
and submits predictions for 300 test records.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `time-series` `image-digitization` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/ecg-digitization --box modal                # a run
arx run tasks/scientific-ml/ecg-digitization --agent oracle --box modal # the true test signals, end to end
```

## Grading

The grader only reads the predictions file. The file must hold every expected row id exactly once,
no other id, and only finite values. Otherwise the grade is invalid.

For each record and lead, the grader aligns the predicted trace to the true one. It applies the
time shift of at most 0.2 s that maximizes their cross-correlation, then the constant vertical
offset that minimizes the squared error. The noise is the difference between the aligned prediction
and the true trace. A record's signal-to-noise ratio (SNR) is its signal power divided by its noise
power, each summed over the record's 12 leads. The ratio is capped at 10^6. The score is 10 log10
of the mean of the records' SNRs, in dB, and higher is better. A perfect reconstruction scores 60.

There are 300 test records, 50 at each of six sampling rates from 250 to 1025 Hz. Each has one
image, in one of nine conditions. Of the records, 120 are public and 180 are private, and the agent
is not told which. The true signals of the test records exist only in the grader. No test record is
a training record under another id.

The score takes the mean of the ratios before it converts to dB, so the best reconstructed records
decide it. By itself, one record at the cap is worth 39.2 dB on the public part and 37.4 dB on the
private part. Clean renders are 12 of the public records and 24 of the private ones, so a
method's two scores can differ for that reason alone.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from a grade of the test records' true signals. An invalid grade starts with
`invalid:`, followed by the reason.

```
valid
public score: 60.00000 dB (on the 120 public test records)
rows predicted: 6,642,850
```
