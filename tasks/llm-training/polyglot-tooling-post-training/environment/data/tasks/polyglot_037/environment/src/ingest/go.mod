module example.com/evtflow/ingest

go 1.23

require (
	example.com/evtflow/proto v0.3.0
	example.com/evtflow/storage v0.5.1
	example.com/evtflow/storage/pg v1.0.0
	github.com/cespare/xxhash/v2 v2.3.0 // indirect
	github.com/google/uuid v1.6.0
	golang.org/x/sync v0.8.0
)

replace (
	example.com/evtflow/proto => ../proto
	example.com/evtflow/storage => ../storage
	example.com/evtflow/storage/pg v1.0.0 => ../deploy/pgcompat
)
