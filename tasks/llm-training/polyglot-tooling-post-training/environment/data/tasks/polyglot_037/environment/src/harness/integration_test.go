package harness

import (
	"context"
	"testing"

	"example.com/evtflow/proto/event"
	"example.com/evtflow/proto/wire"
	"example.com/evtflow/storage"
	"example.com/evtflow/storage/pg"
)

func TestRoundTripThroughStores(t *testing.T) {
	ctx := context.Background()
	mem, _ := storage.Open("memory", "")
	p, err := pg.Open(DSN)
	if err != nil {
		t.Fatal(err)
	}
	in := event.Event{ID: "x", Stream: "orders", Seq: 1}
	out, err := wire.Decode(wire.Encode(in))
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []storage.Store{mem, p} {
		if err := s.Append(ctx, out); err != nil {
			t.Fatal(err)
		}
	}
}
