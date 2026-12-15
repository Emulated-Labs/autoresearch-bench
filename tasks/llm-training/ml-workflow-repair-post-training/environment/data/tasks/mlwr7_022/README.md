# Shadow traffic report

Analyze synthetic access records against an Envoy route configuration to compute paired prediction disagreements and missing mirrors. The route order, retry order, timeout boundary, response status, and selection flag each affect the report. A solution can parse the configuration and logs, retain the last shadow record per ID, and aggregate the eligible pairs.
