# The dataset

Instance segmentation of cells in light microscopy: 1,131 images in two splits. Every labelled
instance is one cell.

| Split | Images | Labels |
|---|---|---|
| `train/` | 875 | `train/labels.csv` |
| `test/` | 256 | none (held out) |

The images are in `train/data/` and `test/data/`, 8-bit PNG, grayscale or RGB, of various sizes.

## labels.csv

One row per cell:

- `id`: the image id (the file name without `.png`)
- `annotation`: the cell's mask, run-length encoded: space-separated `start length` pairs, with
  pixels 1-indexed and numbered top-to-bottom then left-to-right (column-major)
- `width`, `height`: the image's size
- `group`: `g1` to `g5`. Images in a group share an imaging modality and subject type.

Cells may overlap in some groups, and each cell is its own row.

## sample_predictions.csv

Header `id,predicted`, then one row for each of the 256 test ids with `predicted` empty: a valid
predictions file that finds no cells. Predictions use the same encoding as `annotation`, one row per
predicted cell.
