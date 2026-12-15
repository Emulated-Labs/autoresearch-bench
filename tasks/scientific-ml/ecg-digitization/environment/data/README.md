# The dataset

12-lead ECGs, each printed as one page and imaged, in two splits.

| Split | Index | Files |
|---|---|---|
| `train/` | `train.csv`: id, fs, sig_len | `train/<id>/<id>.csv`, the record's true signals, and `train/<id>/<id>-v*.{png,jpg}`, nine images of its printed page |
| `test/` | `test.csv`: id, lead, fs, number_of_rows | `test/<id>.jpg`, one image of each of the 300 records' printed page, with no signals (held out) |

A record is one 12-lead ECG, 10 seconds long, sampled at `fs` Hz (`fs` is one of 250, 256, 500,
512, 1000 and 1025, and `sig_len = fs * 10`).

## The printed page

Each record is printed as one page in the standard 3x4 layout with a lead II rhythm strip, at
25 mm/s and 10 mm/mV against the background grid. Lead II is printed for the full 10 seconds, and
every other lead for one 2.5 second column:

| Column | Seconds | Leads |
|---|---|---|
| 1 | 0 to 2.5 | I, II, III |
| 2 | 2.5 to 5 | aVR, aVL, aVF |
| 3 | 5 to 7.5 | V1, V2, V3 |
| 4 | 7.5 to 10 | V4, V5, V6 |

The pages carry a printed header (an id string, age, sex, a date, sometimes a QR code). It is page
decoration.

## The signals of a training record

`train/<id>/<id>.csv` has `sig_len` rows and twelve columns (I, II, III, aVR, aVL, aVF, V1 to V6),
in millivolts. Each lead holds numbers only inside the window where it is printed and NaN outside
it. Lead II is filled throughout. Those windows are what you reconstruct for the test records.

## The images

Every training record has nine images of the same printed page:

- `v1` a clean digital render of the page (PNG)
- `v2` a colour print, scanned in colour (JPEG)
- `v3` a colour print, scanned in black and white (PNG)
- `v4` a phone photo of the printed page (JPEG)
- `v5` a phone photo of the page shown on a laptop screen (JPEG)
- `v6` a phone photo of a stained and soaked printout (JPEG)
- `v7` a phone photo of a heavily damaged printout (JPEG)
- `v8` a colour scan of a mold-degraded printout (JPEG)
- `v9` a black and white scan of a mold-degraded printout (JPEG)

Each test record has exactly one image (JPEG), of one of these nine kinds, and which kind is not
labelled.

## sample_predictions.csv

A valid predictions file with every value zero. A predictions file has the header `id,value` and
one row per predicted sample:

```
id,value
5001_0_I,0.0421
5001_1_I,0.0388
...
5001_0_II,-0.012
```

`id` is `{record}_{row}_{lead}`: the test record's id, the zero-based sample index within that
lead's window, and the lead's name. Lead II has `fs * 10` rows. Each of the other eleven leads has
`floor(fs * 2.5)` rows, the samples of the 2.5 second window where it is printed. `number_of_rows`
in `test.csv` gives the count for every record and lead. `value` is the voltage in millivolts.
