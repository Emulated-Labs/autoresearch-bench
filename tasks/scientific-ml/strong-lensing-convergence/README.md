# strong-lensing-convergence

The agent infers the 2D dark-matter substructure convergence map inside the Einstein-ring annulus
for 1,600 held-out 128 x 128 strong galaxy-galaxy gravitational lenses. Each lens combines a wide
macro-lens with external shear and multipoles, rare spherical NFW dark-matter subhalos, real
Hubble COSMOS background and foreground galaxies, and an unknown elliptical Gaussian PSF. The agent
gets the exact forward simulator and disjoint pools of real COSMOS training galaxies, and submits
one predicted convergence map per test lens.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `astrophysics` `cosmology` `dark-matter` `strong-lensing` `inverse-problems` `computer-vision` `tpu` |
| **Agent budget** | 12 hours |
| **Resources** | 64 CPUs - 4 Cloud TPU v6e chips - 400 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx) with Compute Engine configured
for Cloud TPU v6e-4 (`[gce]` in `~/.config/arx/config.toml`).

```bash
arx run tasks/scientific-ml/strong-lensing-convergence --box new                  # a run
arx run tasks/scientific-ml/strong-lensing-convergence --agent oracle --box new   # the reference 2D U-Net baseline, end to end
```

## Grading

The agent submits `/app/results/kappa.npy`, a single floating-point NumPy `.npy` array (`float16`,
`float32` or `float64`) of shape `(1600, 128, 128)` and size at most 140 MiB, holding finite
entries of magnitude at most 50. The grader runs none of the agent's code. A missing, symlinked,
unreadable, oversized, wrong-shape, non-floating-point, non-finite or out-of-magnitude file makes
the grade invalid.

The target map `y(x, y)` evaluates the cumulative spherical NFW substructure convergence
`kappa_sub` on the 128 x 128 grid (cusp capped at 0.015 arcsec), zeros pixels outside the scoring
annulus `0.50 <= r <= 1.65` arcsec from the image center, smooths with a 9-tap separable Gaussian
kernel (`sigma = 1.5` pixels, zero boundary), and applies `y = log1p(kappa_s / 0.015)`. The 1,600
test lenses are randomly interleaved into 800 public lenses and 800 private lenses whose target
maps and split labels exist only in the grader. The four galaxy stamp pools (33,000 training
sources, 14,923 training foregrounds, 1,600 test sources and 1,600 test foregrounds) are strictly
pairwise disjoint.

For each split, the grader extracts every pixel inside the fixed scoring annulus
(`simulator.ANNULUS_MASK`) across all 800 lenses and computes the pooled coefficient of
determination `R^2 = 1 - sum((y_pred - y_true)^2) / sum((y_true - mean(y_true))^2)`, where higher
is better. A constant prior-mean map scores roughly 0.0 (the provided radial prior-mean
`sample_kappa.npy` scores `0.02601` public and `0.02877` private) and exact recovery scores 1.0.
Grading runs on CPU in about one second.

The agent can submit as often as it likes, and after each grade it sees the public `R^2`, its
delta-method standard error across lenses, and diagnostic public Pearson correlation, RMSE,
uncompressed `raw_kappa_r2` and `top_half_r2`. Nothing from the private split is shown. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grade of the oracle, a JAX online 2D residual U-Net (width 40) trained
on 384,000 simulated lenses on 4 Cloud TPU v6e chips (private `R^2 = 0.08169`). An invalid grade
starts with `invalid:`, followed by the reason.

```
valid
public R^2: 0.07889 +/- 0.00431 (higher is better, 800 public lenses)
diagnostics: pearson_r 0.28158  rmse 0.35588  raw_kappa_r2 0.01385  top_half_r2 -0.00238
```

## Licences

The background and foreground galaxy postage stamps come from the GalSim COSMOS HST/ACS F814W
(`I < 23.5`) real galaxy training sample, under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0): R. Mandelbaum et al., Zenodo record `3242143`,
https://doi.org/10.5281/zenodo.3242143. The stamps are sky-subtracted, peak-centered, normalized
and radially tapered by `prepare.py` during image build. These changes are not endorsed by the
original authors.
