#!/bin/sh
cd /app
helm upgrade --install inference ./chart \
  -f ci/values-prod.yaml -f ci/values-eu.yaml \
  --set replicaCount=7
