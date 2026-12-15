# Weight tables

The supplied IR contains activation and weight quantizers alongside unquantized layers. The task is to extract the weight tables in consumer order and preserve the distinction between quantization levels and signed integer values. A solution can traverse the graph with OpenVINO and apply the formulas in SPEC.md.
