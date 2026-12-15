// Package memory is an in-process event log.
package memory

import (
	"sync"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage/internal/keys"
)

type Log struct {
	mu   sync.Mutex
	seen map[string]bool
	by   map[string][]event.Event
}

func New() *Log { return &Log{seen: map[string]bool{}, by: map[string][]event.Event{}} }

func (l *Log) Append(e event.Event) error {
	if err := e.Validate(); err != nil {
		return err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	k := keys.Stream(e.Stream, e.Seq)
	if l.seen[k] {
		return nil
	}
	l.seen[k] = true
	l.by[e.Stream] = append(l.by[e.Stream], e)
	return nil
}

func (l *Log) Read(stream string, from uint64) []event.Event {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []event.Event
	for _, e := range l.by[stream] {
		if e.Seq >= from {
			out = append(out, e)
		}
	}
	return out
}
