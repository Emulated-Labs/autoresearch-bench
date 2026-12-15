# Client suite

The four SDK targets use the schemas under `schemas/`. The generator emits a normalized public surface for each schema. `generator/legacy.py` implements the retired v1 behavior and `generator/engine.py` accepts only v2 profiles. The converter preserves only options present in the old file. Client crates and examples document intended downstream uses; the release scripts consume generated surfaces.

A surface consists of operation names in schema order, serde field mappings and optional markers in field order, and sorted enabled features. A migration is compatible only if all three lists match the legacy surface. A v2 profile must state all four options. Features are sets; serialize them in sorted order. The `retained` object is the complete effective v2 profile, with sorted features.
