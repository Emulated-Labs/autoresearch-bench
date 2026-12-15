// Package storage defines the event store abstraction and a registry of backends.
package storage

import (
	"context"
	"fmt"
	"sort"

	"example.com/evtflow/proto/event"
)

// Store is an append-only event store.
type Store interface {
	Append(ctx context.Context, e event.Event) error
	Read(ctx context.Context, stream string, from uint64) ([]event.Event, error)
}

// Opener builds a Store from a location string.
type Opener func(loc string) (Store, error)

var openers = map[string]Opener{}

// Register adds a backend; it panics on duplicates.
func Register(name string, o Opener) {
	if _, dup := openers[name]; dup {
		panic("storage: duplicate backend " + name)
	}
	openers[name] = o
}

// Open opens the named backend.
func Open(name, loc string) (Store, error) {
	o, ok := openers[name]
	if !ok {
		return nil, fmt.Errorf("storage: unknown backend %q", name)
	}
	return o(loc)
}

// Backends lists registered backend names.
func Backends() []string {
	out := make([]string, 0, len(openers))
	for n := range openers {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}
