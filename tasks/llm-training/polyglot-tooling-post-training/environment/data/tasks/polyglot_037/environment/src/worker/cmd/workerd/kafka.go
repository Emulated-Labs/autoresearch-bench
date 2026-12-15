//go:build kafka

package main

import "example.com/evtflow/storage/batch"

var _ = batch.Batcher{Max: 100}
