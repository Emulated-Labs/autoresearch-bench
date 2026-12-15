SPECS := $(wildcard plugins/*/spec.json)
MANIFESTS := $(patsubst plugins/%/spec.json,generated/%.json,$(SPECS))
.PHONY: all clean
all: manifests cmd/watch/index.json
manifests: $(MANIFESTS)
generated/%.json: plugins/%/spec.json cmd/generate/main.go
	go run ./cmd/generate manifest $<
cmd/watch/index.json: cmd/generate/main.go
	go run ./cmd/generate index generated
clean:
	rm -rf generated cmd/watch/index.json watch
