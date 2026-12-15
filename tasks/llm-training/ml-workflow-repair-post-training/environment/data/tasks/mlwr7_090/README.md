# Recovering sharded weights

The supplied export repacks trained MobileNet weights into three manifest groups. Each group combines several tensors and stores some in reduced precision, with shard cuts independent of tensor boundaries. Reconstruct the streams, decode each tensor and write a safetensors checkpoint. The reference implementation constructs the checkpoint directly from the manifest and shard bytes.
