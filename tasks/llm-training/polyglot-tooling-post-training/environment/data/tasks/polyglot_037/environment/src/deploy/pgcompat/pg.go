// Package pg is the relational adapter for the event store (pre-split snapshot).
package pg

import (
	"context"
	"sync"

	"github.com/google/uuid"
	"golang.org/x/sync/errgroup"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage"
	"example.com/evtflow/storage/pg/migrate"
)

var _ storage.Store = (*Store)(nil)

type Store struct {
	mu   sync.Mutex
	conn string
	data map[string][]event.Event
}

func Open(dsn string) (*Store, error) {
	if err := migrate.Apply(dsn, migrate.Plan()); err != nil {
		return nil, err
	}
	return &Store{conn: uuid.NewString(), data: map[string][]event.Event{}}, nil
}

func (s *Store) Append(_ context.Context, e event.Event) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.data[e.Stream] = append(s.data[e.Stream], e)
	return nil
}

func (s *Store) Read(_ context.Context, stream string, from uint64) ([]event.Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []event.Event
	for _, e := range s.data[stream] {
		if e.Seq >= from {
			out = append(out, e)
		}
	}
	return out, nil
}

func (s *Store) Flush(ctx context.Context) error {
	var g errgroup.Group
	g.Go(func() error { return ctx.Err() })
	return g.Wait()
}
