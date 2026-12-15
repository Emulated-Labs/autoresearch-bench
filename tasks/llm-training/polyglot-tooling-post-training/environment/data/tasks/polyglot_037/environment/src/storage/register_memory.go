package storage

import (
	"context"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage/memory"
)

type memStore struct{ m *memory.Log }

func (s memStore) Append(_ context.Context, e event.Event) error { return s.m.Append(e) }
func (s memStore) Read(_ context.Context, st string, from uint64) ([]event.Event, error) {
	return s.m.Read(st, from), nil
}

func init() {
	Register("memory", func(string) (Store, error) { return memStore{memory.New()}, nil })
}
