# The data

Two recordings of one mouse foraging in the same open-field arena, made some days apart:
two-photon calcium imaging of hippocampal CA1 through a head-mounted microscope, with a camera
under the arena tracking the animal.

| File | What it is |
|---|---|
| `pair.json` | the days between the recordings, the frame rate (14.5 Hz), each recording's focal-plane depths and box size, the frame counts, and where day B's stream is split into the dev and the test stretch |
| `day_a/frames.tif` | day A, every frame |
| `day_a/tracking.csv` | day A's positions, one row per frame |
| `day_b_calibration/frames.tif` | day B's first minutes, with no tracking |

## frames.tif

Raw frames, int16, 256 x 256, in the order they were acquired. The imaging is dual-plane and the
planes are interleaved: even frames are plane 0 and odd frames are plane 1. A stretch cut out of
a recording keeps the planes in that order only if it starts on an even frame.

## tracking.csv

One row per frame: `frame, t_s, head_x_cm, head_y_cm, speed_cm_s, reliable, scored`.

- `head_x_cm`, `head_y_cm`: the head's position in arena centimetres. The origin is the
  bottom-left corner of the box, x runs along the bottom edge and y along the left edge. The
  positions are computed from the box corners tracked in each recording, so both days share one
  frame even though the camera moved between them. They are lightly smoothed.
- `reliable`: 0 where the tracker's confidence was low or the geometry was impossible. The
  positions of those frames are interpolated.
- `scored`: `reliable` and a speed above 2 cm/s. These are the frames a grade scores.
