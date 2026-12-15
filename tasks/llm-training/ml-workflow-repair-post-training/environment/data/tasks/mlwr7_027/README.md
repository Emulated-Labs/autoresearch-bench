# Prediction cache audit

Reconstruct cache hits and stale-model responses from a request trace, deployment timeline and Redis command stream. The replay must preserve command order, expiration boundaries, invalidations and the key transition. The supplied normalizer defines the key bytes; the reference computes the audit by replaying the trace.
