# glass-melt-structure

The agent works out the atomic structure of 31 glasses and melts well enough to predict how they
scatter X-rays and neutrons. The goal is predicted structure factors as close as possible to
measurements the agent never sees.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `materials-science` `glass` `molten-salt` `total-scattering` `molecular-dynamics` `reverse-monte-carlo` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 64 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/glass-melt-structure --box modal                # a run
arx run tasks/scientific-ml/glass-melt-structure --agent oracle --box modal # the reference predictions
```

## Grading

The agent submits one file, `predictions.csv`, with a column for each of 33 predicted curves on
k = 0.50, 0.51, ..., 20.00 1/A.

For 22 of the 23 oxide glasses and for the Yb3Al5O12 melt, the agent is given the measured X-ray
total structure factor S(k) and predicts the measured neutron S(k). The last glass has no X-ray
curve, and its neutron S(k) is predicted all the same. The melt's neutron S(k) was measured on three
samples with different ytterbium isotopes, so it has three predicted curves. X-rays mostly see the
heavier atoms, such as Zn, Nb, Ti and Yb, and neutrons mostly see oxygen, so a model that fits the
X-ray curve for the wrong reasons fails the neutron one. For the chlorides nothing measured is
given, and the agent predicts their measured X-ray S(k).

The eight melts are below. The Yb3Al5O12 melt is at 2250 K and the chlorides are at 1173 K, with
each salt's mol % in the order of the name.

- Yb3Al5O12
- LaCl3-KCl 20:80
- LaCl3-KCl 50:50
- LaCl3-NaCl 20:80
- LaCl3-NaCl 50:50
- LaCl3-MgCl2 20:80
- LaCl3-MgCl2 50:50
- LaCl3-NaCl-MgCl2 20:50:30

Each predicted curve and its measurement are turned into D(r), the distribution of distances between
atoms, by one fixed Lorch-windowed sine transform over k = 0.8 to 20 1/A, or to 14.9 1/A for the
chlorides, whose measurements end sooner. A curve's error is Wright's R_chi over r = 1.2 to 10 A:
the root of the summed squared difference between the predicted and the measured D(r), relative to
the root of the summed square of the measured D(r). Nothing is fitted, so a wrong scale or shift
counts against a prediction. R_chi is 0 for a perfect prediction and 1 for S(k) = 1. LaCl3-NaCl
20:80 was measured twice, and its error is the mean over the two measurements. The score of a set
of families is the mean over the families of each family's mean R_chi, so every family counts the
same. Lower is better.

The public part is the 16 `zas` glasses, and the private part is the other four families. Curves
within a family are much alike, so each family is wholly public or wholly private, and the public
score tells the agent nothing about a private curve. The measured curves are all published. The
agent has no network, and its instructions forbid recalling the curves from the publications.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grade of the reference, molecular dynamics of every material that uses
none of the given curves. An invalid grade starts with `invalid:`, followed by the reason.

```
valid
public score: 0.21708 (mean R_chi of the 16 zas columns, lower is better)
```

## Licences

The measured curves are published neutron and high-energy X-ray diffraction data under CC BY 4.0.
`environment/data/README.md` credits the four data sets the agent gets. The held-out neutron curves
come from the same data sets as the given X-ray curves, the `ybag` ones from the figshare records
doi:10.60893/figshare.jcp.28520096, .28520099 and .28520102. The held-out chloride curves are from
B. Borah et al., Zenodo doi:10.5281/zenodo.19006532, with J. Am. Chem. Soc. 148, 12476 (2026), and
M. S. Emerson et al., Zenodo doi:10.5281/zenodo.10856841, with J. Phys. Chem. B 128, 3972 (2024).
The `zas`, `nbp` and `tip` curves were read from the data sets' figure files with the offsets that
stack them taken off, and the chloride files that store S(Q) - 1 have 1 added. Nothing else was
changed. The MACE-MP-0 weights in the agent's image are under the MIT licence.
