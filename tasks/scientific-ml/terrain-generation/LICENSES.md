# Sources and licences

The task is for benchmark use, which is non-commercial.

| What | Where | Terms |
|---|---|---|
| The terrain tiles, land (the agent's `/app/data/train/`, and everything in `tests/heldout/` and the copy bank, which are computed from tiles) | MERIT DEM: Yamazaki, D., Ikeshima, D., Tawatari, R., Yamaguchi, T., O'Loughlin, F., Neal, J. C., Sampson, C. C., Kanae, S. and Bates, P. D., "A high-accuracy map of global terrain elevations", Geophysical Research Letters 44, 5844-5853 (2017), https://doi.org/10.1002/2017GL072874, https://global-hydrodynamics.github.io/MERIT_DEM/ | CC BY-NC 4.0 (MERIT DEM is offered under CC BY-NC 4.0 or ODbL 1.0, and this non-commercial use takes CC BY-NC 4.0) |
| The terrain tiles, sea floor | ETOPO 2022 Global Relief Model (30 arc-second bed elevation), NOAA National Centers for Environmental Information, https://doi.org/10.25921/fd45-gt74 | Public domain |
| `/app/terrain-diffusion/` (fetched by the agent's image at a pinned commit) and the code copied into the released-weights control by build/controls.py | Terrain Diffusion, https://github.com/xandergos/terrain-diffusion | MIT, notice below |
| The Inception v3 weights both images fetch | torch-fidelity, https://github.com/toshas/torch-fidelity | Apache 2.0 |

The Terrain Diffusion notice, which the licence requires:

```
MIT License

Copyright (c) 2025 Alexander Goslin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
