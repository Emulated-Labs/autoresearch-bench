// Package pg is the relational adapter for the event store (a simulated server).
package pg

import (
	"context"
	"sync"

	"golang.org/x/sync/errgroup"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage"
	"example.com/evtflow/storage/pg/migrate"
)

var _ storage.Store = (*Store)(nil)

// Store keeps events per stream and flushes them to "shards" concurrently.
type Store struct {
	mu     sync.Mutex
	shards int
	data   map[string][]event.Event
}

// Open connects to dsn and applies pending migrations.
func Open(dsn string) (*Store, error) {
	if err := migrate.Apply(dsn, migrate.Plan()); err != nil {
		return nil, err
	}
	return &Store{shards: 4, data: map[string][]event.Event{}}, nil
}

func (s *Store) Append(_ context.Context, e event.Event) error {
	if err := e.Validate(); err != nil {
		return err
	}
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

// Flush writes every shard in parallel.
func (s *Store) Flush(ctx context.Context) error {
	g, ctx := errgroup.WithContext(ctx)
	for i := 0; i < s.shards; i++ {
		g.Go(func() error { return ctx.Err() })
	}
	return g.Wait()
}
