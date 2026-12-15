# Terrain tiles

`train/<n>.tif` is one tile of the Earth's surface: a 2048 x 2048 GeoTIFF of float32 elevation in
metres, ZSTD-compressed, one band, with no coordinate system stored in the file. Pixels are about
92 m apart, so a tile covers about 189 km by 189 km. North is up and east is right.

Land elevation comes from MERIT DEM (90 m, 3 arc-seconds). Below sea level over the ocean, the
elevation is ETOPO 2022 bathymetry at 30 arc-seconds, resampled to the tile's grid, so the sea floor
is much smoother than land. A pixel above 0 m is land. No tile has missing values.

The tiles are cells of an equal-area grid between latitudes 60 S and 60 N: bands about 1.695
degrees tall, each cut into cells as wide as the band is tall at its middle latitude (so cells get
wider in longitude towards the poles). `n` is the cell's index, counted along each band from 180 W
eastwards and band by band from 60 S northwards. `cells.csv` gives every training cell's index and
its bounds in degrees (`cell`, `min_lon`, `min_lat`, `max_lon`, `max_lat`). Neighbouring cells meet
edge to edge without overlap.

The cells were split at random into training and held-out cells. Only the training cells are here.
Most cells are open ocean.

Licences: the tiles are given for non-commercial benchmark use. MERIT DEM (Yamazaki et al. 2017,
Geophysical Research Letters 44, 5844 to 5853) is used under CC BY-NC 4.0. ETOPO 2022 (NOAA
National Centers for Environmental Information) is in the public domain.
