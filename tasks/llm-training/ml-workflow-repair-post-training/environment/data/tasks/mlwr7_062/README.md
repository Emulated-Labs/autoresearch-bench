# Effective release values

A release combines chart defaults, environment files and a command-line override. The requested array contains four effective Helm values. One solution renders the chart locally with the deployment arguments, reads the values exposed in its ConfigMap, and writes the requested fields as JSON.
