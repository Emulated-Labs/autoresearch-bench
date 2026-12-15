# Distributed synchronization ledger

Reconstruct the synchronization events of an accumulated-gradient training run from per-rank communication-hook records. The intended context flags do not always describe the events that happened. A solution aligns the hook records to backwards, excludes the interrupted suffix, and aggregates early synchronization traffic across ranks.
