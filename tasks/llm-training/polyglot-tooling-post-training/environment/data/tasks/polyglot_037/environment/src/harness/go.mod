module example.com/evtflow/harness

go 1.23

require (
	example.com/evtflow/proto v0.3.0
	example.com/evtflow/storage v0.5.1
	example.com/evtflow/storage/pg v1.0.0
)

replace (
	example.com/evtflow/proto => ../proto
	example.com/evtflow/storage => ../storage
	example.com/evtflow/storage/pg => ../storage/pg
)
