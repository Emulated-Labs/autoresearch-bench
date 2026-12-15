# Data dictionary

All arrays under `/app/data` are read-only NumPy `.npy` files built with `/app/simulator.py` from cleaned HST/ACS F814W (`I < 23.5`) COSMOS galaxy postage stamps. The four galaxy pools (`train_sources`, `train_foregrounds`, hidden test sources, and hidden test foregrounds) are strictly pairwise disjoint.

| File | Shape | Dtype | Contents |
| --- | --- | --- | --- |
| `train_sources.npy` | `(33000, 64, 64)` | `float16` | Cleaned, peak-centered, radially tapered real COSMOS stamps reserved for background source galaxies. |
| `train_foregrounds.npy` | `(14923, 64, 64)` | `float16` | Cleaned, peak-centered, radially tapered real COSMOS stamps reserved for foreground lens galaxy light. |
| `test_images.npy` | `(1600, 128, 128)` | `float32` | 1,600 held-out noisy strong-lens images at `0.03` arcsec per pixel (`98 MiB`). Per-lens macro-lens parameters, PSF parameters, background noise level `sigma_bg`, and subhalos are hidden. |
| `sample_kappa.npy` | `(1600, 128, 128)` | `float16` | Valid submission holding a synthetic prior-mean target map inside the scoring annulus `0.50 <= r <= 1.65` arcsec and zeros outside (`50 MiB`). |

## Output file

Write `/app/results/kappa.npy` as a single floating-point `.npy` array (`float16`, `float32`, or `float64`, at most `140 MiB`) of shape `(1600, 128, 128)` containing predicted smoothed, log-compressed convergence maps `y = log1p(kappa_s / 0.015)` for the 1,600 test lenses. Only pixels inside `simulator.ANNULUS_MASK` (`0.50 <= r <= 1.65` arcsec) contribute to the score, though every pixel in the file must be finite with magnitude at most `50`.
