PROFILE ?= dev
.PHONY: all clean
all:
	python3 build.py $(PROFILE) generated
	go build -o generated/consumer consumer.go
clean:
	rm -rf generated
