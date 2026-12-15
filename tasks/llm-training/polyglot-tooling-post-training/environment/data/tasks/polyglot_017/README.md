# Protocol reconciliation

The workspace models an API platform during a staged protocol migration. Its old TypeScript client and Go worker retain legacy shapes while the control plane advertises capabilities. The version declarations and migration rules define the target wire contract; producer records exercise negotiation and translation. A solution derives the layouts and each digest from those inputs.
