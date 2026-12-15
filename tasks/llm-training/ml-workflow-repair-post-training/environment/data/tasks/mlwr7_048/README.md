# Model shape replay

The input combines an OVMS model configuration, upstream OpenVINO IR graphs, and an ordered request trace. The task is to reconstruct each model's state and count transitions and refusals. The fixed-shape ranges are inclusive; an invalid batch-auto request leaves its previous batch intact. A solution can parse the configuration and IR, then replay the trace once while tracking a shape per model.
