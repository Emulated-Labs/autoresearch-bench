Compare the legacy and current Go protobuf serializers using the messages in `/app/cases.json`. Decode each case as the protobuf message identified in the file before serializing it.

Write `/app/answer.json` as a JSON array in case order. Each row must contain the case `id` and the decoded JSON values produced by `jsonpb` with original field names and defaults enabled, `protojson` with default options, and `protojson` with original field names and unpopulated fields enabled. Use the field names `id`, `legacy`, `default`, and `compatible`. Preserve JSON types and array order; object key order does not matter.

The Go module in `/app` contains both protobuf libraries and their dependencies. You have 30 minutes, 4 CPU cores, 8 GB memory, no GPU, and no internet access.
