// Package wal is a checksummed write-ahead log (enabled with the walsync build tag).
package wal

import (
	"fmt"
	"sync"

	"github.com/cespare/xxhash/v2"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/proto/wire"
	"example.com/evtflow/storage/internal/keys"
)

type record struct {
	frame []byte
	sum   uint64
}

type Log struct {
	dir string
	mu  sync.Mutex
	rec map[string][]record
}

func New(dir string) *Log { return &Log{dir: dir, rec: map[string][]record{}} }

func (l *Log) Append(e event.Event) error {
	if err := e.Validate(); err != nil {
		return err
	}
	f := wire.Encode(e)
	l.mu.Lock()
	defer l.mu.Unlock()
	l.rec[e.Stream] = append(l.rec[e.Stream], record{f, xxhash.Sum64(f)})
	_ = keys.Stream(e.Stream, e.Seq)
	return nil
}

func (l *Log) Read(stream string, from uint64) ([]event.Event, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out []event.Event
	for _, r := range l.rec[stream] {
		if xxhash.Sum64(r.frame) != r.sum {
			return nil, fmt.Errorf("wal: corrupt record in %s", stream)
		}
		e, err := wire.Decode(r.frame)
		if err != nil {
			return nil, err
		}
		if e.Seq >= from {
			out = append(out, e)
		}
	}
	return out, nil
}
