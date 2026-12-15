module example.com/evtflow/storage/pg

go 1.23

require (
	example.com/evtflow/proto v0.3.0
	example.com/evtflow/storage v0.5.1
	golang.org/x/sync v0.8.0
)

replace (
	example.com/evtflow/proto => ../../proto
	example.com/evtflow/storage => ../
)
