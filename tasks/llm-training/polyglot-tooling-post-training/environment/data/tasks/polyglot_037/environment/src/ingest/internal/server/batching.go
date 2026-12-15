package server

import (
	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage/batch"
)

// Coalesce groups events into batches of n.
func Coalesce(evs []event.Event, n int) [][]event.Event {
	b := batch.Batcher{Max: n}
	var out [][]event.Event
	for _, e := range evs {
		if full := b.Add(e); full != nil {
			out = append(out, full)
		}
	}
	return out
}
