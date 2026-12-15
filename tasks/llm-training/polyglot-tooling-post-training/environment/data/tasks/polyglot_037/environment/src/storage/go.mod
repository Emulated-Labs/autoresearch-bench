module example.com/evtflow/storage

go 1.23

require (
	example.com/evtflow/proto v0.3.0
	github.com/cespare/xxhash/v2 v2.3.0
)

replace example.com/evtflow/proto => ../proto
