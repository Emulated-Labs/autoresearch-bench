//go:build walsync

package storage

import (
	"context"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage/wal"
)

type walStore struct{ l *wal.Log }

func (s walStore) Append(_ context.Context, e event.Event) error { return s.l.Append(e) }
func (s walStore) Read(_ context.Context, st string, from uint64) ([]event.Event, error) {
	return s.l.Read(st, from)
}

func init() {
	Register("wal", func(dir string) (Store, error) { return walStore{wal.New(dir)}, nil })
}
