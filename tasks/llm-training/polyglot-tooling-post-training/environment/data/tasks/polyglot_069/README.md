# Provisioning dependency inventory

The provisioning repository contains versioned modules for protocol exchange, an adapter interface, a simulator and platform adapters. The proxy represents published releases. The Windows adapter's optional hardware import exposes a missing release dependency. A solution repairs the adapter metadata in an isolated copy and uses Go's platform and tag selection to enumerate packages reached by each consumer, then associates each package with its original release archive digest.
