package server

import (
	"context"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/storage/pg"
)

// MirrorToPG copies events into the relational store.
func MirrorToPG(ctx context.Context, dsn string, evs []event.Event) error {
	p, err := pg.Open(dsn)
	if err != nil {
		return err
	}
	for _, e := range evs {
		if err := p.Append(ctx, e); err != nil {
			return err
		}
	}
	return p.Flush(ctx)
}
