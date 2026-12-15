# Encoder checkpoint port

An MLX encoder checkpoint must be translated to the state dictionary of its PyTorch counterpart. The checkpoint and sample inputs are synthetically initialized; no speech dataset is required. The port preserves convolution layouts, projection packing and the nonpersistent position table. A direct conversion of the arrays and a strict load yield the corresponding encoder.
