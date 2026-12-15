# The materials

Thirty-one materials in five families, all measured by neutron or high-energy X-ray diffraction:

| Family | Materials | Given | Predicted |
| --- | --- | --- | --- |
| `zas` | 16 glasses of (ZnO)x (Al2O3)y (SiO2)1-x-y at room temperature, `zas01` to `zas16` | X-ray S(k) | neutron S(k) |
| `nbp` | 4 glasses of (Nb2O5)x (NaPO3)1-x at room temperature, `nbp025`, `nbp100`, `nbp200`, `nbp400` (nominal x = 0.025, 0.10, 0.20, 0.40) | X-ray S(k), except for `nbp100` | neutron S(k) |
| `tip` | 3 glasses of (TiO2)x (P2O5)1-x at room temperature, `tip715`, `tip741`, `tip750` | X-ray S(k) | neutron S(k) |
| `ybag` | the Yb3Al5O12 melt at 2250 K, `ybag` | X-ray S(k) | the neutron S(k) of three samples whose Yb is enriched in 172Yb, enriched in 174Yb, or natural |
| `chloride` | 7 melts of LaCl3 with KCl, NaCl or MgCl2 at 1173 K, `lak2080`, `lak5050`, `lana2080`, `lana5050`, `lamg2080`, `lamg5050`, `lanamg205030` (the mol % of each salt in the order of the name) | nothing | X-ray S(k) |

## Files

- `materials.json`: `families` holds each family's system, how its samples were made, notes where there are any, and
  the X-ray form-factor coefficients of its elements. `materials` holds each material's family,
  composition (mole fractions and atomic fractions), atom number density (1/A^3), mass density
  when it was measured or stated, temperature (K), the file of its given X-ray curve (`given`),
  and the columns predicted for it (`predict`), with the coherent neutron scattering lengths (fm)
  of each neutron column.
- `xray/<material>.csv`: a measured X-ray S(k), a header `k,S` and then rows of k (1/A,
  increasing) and S(k). The curves keep the k range and the spacing they were published on, which
  differ from material to material. `zas01`, `zas04`, `zas09` and `zas13` run to about 107 1/A and
  approach 1 smoothly beyond about 30 1/A, as published.
- `sample_predictions.csv`: a predictions file in the right format, S(k) = 1 in every column.

## Conventions

Every S(k) here, given or predicted, is the Faber-Ziman total structure factor

S(k) = 1 + sum_a sum_b c_a c_b w_a(k) w_b(k) [S_ab(k) - 1] / [sum_a c_a w_a(k)]^2,

summed over ordered pairs of elements, with c_a the atomic fractions, and

S_ab(k) - 1 = 4 pi rho integral r^2 [g_ab(r) - 1] sin(k r) / (k r) dr,

with rho the atom number density and g_ab(r) the partial pair distribution functions. S(k) tends to
1 at high k. For neutrons w_a is the coherent scattering length b_a in `materials.json`. For X-rays
w_a(k) is the neutral-atom form factor f_a(k) = c + sum_i a_i exp(-b_i s^2), with s = k / (4 pi) in
1/A and the coefficients `a`, `b` and `c` of the material's family in `materials.json`.

## Predictions

`/app/results/predictions.csv` has a header `k,<column>,...` with every column of `metric.COLUMNS`
in that order (the same as `sample_predictions.csv`), then one row for each k = 0.50, 0.51, ...,
20.00 1/A, each value a finite number with absolute value at most 1000. `/app/metric.py` checks a
file and computes R_chi, and its docstring says how a column is scored.

## Sources and licences

The given curves are published measurements, under the Creative Commons Attribution 4.0
International licence (https://creativecommons.org/licenses/by/4.0/). The `zas`, `nbp` and `tip`
curves were read from the data sets' figure files, with the vertical offsets the figures stack
them by taken off. The `ybag` curve is as published.

- `zas`: P. S. Salmon and A. Zeidler, data sets for "Mapping the structural trends in zinc
  aluminosilicate glasses", University of Bath Research Data Archive, doi:10.15125/bath-01200, with
  E. Mendes Da Silva et al., J. Chem. Phys. 159, 064501 (2023), doi:10.1063/5.0157790.
- `nbp`: P. S. Salmon, E. Giron Lange, A. Zeidler, H. Bradtmuller, L. Ensuncho, G. J. Cuello and
  H. Eckert, data sets for "Transition from a phosphate to niobate network structure in vitreous
  Nb2O5-NaPO3", University of Bath Research Data Archive, doi:10.15125/bath-01565, with J. Chem.
  Phys. 163, 144510 (2025), doi:10.1063/5.0290349.
- `tip`: P. S. Salmon and A. Zeidler, data sets for "Titanium phosphate glasses: Beyond tetrahedral
  network structures", University of Bath Research Data Archive, doi:10.15125/bath-01590, with
  E. Giron Lange et al., J. Chem. Phys. 163, 244501 (2025), doi:10.1063/5.0301521.
- `ybag`: S. K. Wilke, A. Al-Rubkhi, C. J. Benmore, J. Neuefeind, C. Koyama, T. Ishikawa,
  R. Shimonishi and R. Weber, supplementary data for "Structure of molten ytterbium aluminum
  garnet", J. Chem. Phys. 162, 124501 (2025), doi:10.1063/5.0254095, figshare
  doi:10.60893/figshare.jcp.28520093.

The X-ray form-factor coefficients are five-Gaussian neutral-atom fits (Acta Cryst. A51, 416) for
`zas` and `chloride`, and the four-Gaussian fits of the International Tables for Crystallography,
Vol. C, for `nbp`, `tip` and `ybag`. No endorsement by the authors or publishers is implied.

The MACE-MP-0 weights in `/opt/models` are under the MIT licence in `/opt/models/LICENSE`.
