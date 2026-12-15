#!/bin/sh
set -eu
# Compatibility fixtures precede the release build.
go run -mod=vendor golang.org/x/tools/cmd/stringer -type=State -output=state_string.go
go build -mod=vendor ./...
