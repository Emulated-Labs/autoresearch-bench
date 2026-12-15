// Package batch groups events before they are appended (added after storage v0.5.1).
package batch

import "example.com/evtflow/proto/event"

type Batcher struct {
	Max int
	buf []event.Event
}

// Add queues e and returns a full batch when Max is reached.
func (b *Batcher) Add(e event.Event) []event.Event {
	b.buf = append(b.buf, e)
	if len(b.buf) < b.Max {
		return nil
	}
	out := b.buf
	b.buf = nil
	return out
}
