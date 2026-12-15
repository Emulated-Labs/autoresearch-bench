# Weight table arithmetic

FakeQuantize has data X, input_low IL, input_high IH, output_low OL and output_high OH, in that order, and a `levels` attribute L. Ranges use NumPy broadcasting against X. Let B be 128 for L=256 and 127 for L=255. All range values and X, after any graph Convert, are promoted to float64 before arithmetic. The output arrays are

- `q = round_even((clip(X, IL, IH) - IL) / (IH - IL) * (L - 1)) - B`;
- `scale = (OH - OL) / (L - 1)`;
- `zp = -B - OL / scale`.

`round_even` rounds to nearest integer with ties to even. In real arithmetic the dequantized value is `(q - zp) * scale`. Scale and zp retain the range element order when flattened.

For the practice model, `practice_conv.q` is `[-127, -63, 0, 127, -127, -42, 42, 127]` in weight order, `scale` is `[2/254, 3/254]`, and `zp` is `[0, -127]`.
