# Archive rules

An archive conforms if both rules hold:

1. It contains a root entry named `model_index.json` whose contents are a JSON object. For example, an index containing `[]` does not conform.
2. Every entry uses ZIP method STORED (0). For example, an archive with a DEFLATED entry does not conform.

For the safetensors entry, its data starts at the local header offset plus 30 plus the filename length plus the extra-field length. The two lengths are little-endian 16-bit integers at offsets 26 and 28 in the local header. For example, a local header at byte 100 with filename length 20 and extra-field length 0 has data starting at byte 150.
