# The public bank

`public/maps.bin` is a little-endian uint32 count, then that many pairs of uint32 (the world's seed
and its kind), and `public/levels.json` has one `{"stratum": "<kind>"}` for each pair in the same
order, which `load_bank` in `evaluator/runtime.py` reads. The three kinds differ only in what a
world holds, which `world_init` in `evaluator/native.c` sets.
