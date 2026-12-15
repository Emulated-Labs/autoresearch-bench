# Release build of the ingestion daemon. The vendor tree is committed.
TAGS ?= prod walsync

.PHONY: release dev
release:
	GOWORK=off go build -mod=vendor -tags "$(TAGS)" -o bin/ingestd ./cmd/ingestd

dev:
	go build -o bin/ingestd ./cmd/ingestd
