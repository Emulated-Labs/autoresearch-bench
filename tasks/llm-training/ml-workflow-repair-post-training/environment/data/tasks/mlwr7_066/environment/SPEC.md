# Admission semantics

For each body, inspect `input_ids` and `attention_mask` as rectangular nested arrays. A scalar has shape `()`, an empty list has shape `(0,)`, and a nonempty list has shape `(length,)` followed by its elements' common shape. Unequal element shapes make a list ragged. Reject either ragged array with 400 `bad_json_shape`.

Promote each rank-one array by adding a leading dimension of one. Reject unequal shapes with 400 `mask_mismatch`. If rank is at least two, reject a first dimension over `max_batch` with 413 `batch_too_large`, then a second dimension over `max_seq_len` with 413 `seq_too_long`. Next reject any leaf other than an integer or an integral float, including booleans, with 422 `dtype`. Cast integral floats to integers. Finally reject rank other than two or any zero dimension with 422 `rank`.

For an admitted request, run the model with int64 inputs under their corresponding names. For each batch row take the lowest-index maximum logit. Return its decimal class index; join multiple indices in batch order with `:`. Its status is 200. All admitted token IDs are within the model vocabulary.
