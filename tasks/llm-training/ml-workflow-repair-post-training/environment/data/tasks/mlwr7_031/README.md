# Resolving a changing event log

The input is a collection of Avro object containers with embedded writer schemas and a common reader schema. The task is to resolve the records and serialize the resulting projection in a fixed form. The logs derive from the UCI Bank Marketing dataset, with synthetic fields and schema changes.

A solution can use Avro's schema resolution to process each selected branch independently, then serialize accepted records and list failures in source order.
