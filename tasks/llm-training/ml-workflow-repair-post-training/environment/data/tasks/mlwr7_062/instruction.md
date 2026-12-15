Compute four effective Helm values for the inference release in the deployment command.

Write `/app/out/effective.json` as one JSON array in this order: `replicaCount` (integer), `resources.limits.cpu` (string), `resources.limits.memory` (string), `model.uri` (string). For example, the format is `[3, "one", "two", "three"]`. The dotted names identify nested fields. Include no other values.

Read `/app/chart/values.yaml`, `/app/ci/values-prod.yaml`, `/app/ci/values-eu.yaml`, `/app/ci/deploy.sh`, and `/app/RULES.md`. The chart is in `/app/chart/`; `/app/chart/templates/configmap.yaml` exposes its effective values as JSON. Helm 3.16.4 is installed and can render the chart locally without a cluster.

Time limit: 30 minutes. Machine: 4 CPUs, 8 GB RAM, no GPU, no internet access.
