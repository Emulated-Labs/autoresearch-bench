package server

import (
	"context"
	"testing"

	"example.com/evtflow/ingest/internal/config"
	"example.com/evtflow/proto/event"
	"example.com/evtflow/proto/wire"
	"example.com/evtflow/storage"
)

func TestHandle(t *testing.T) {
	st, err := storage.Open("memory", "")
	if err != nil {
		t.Fatal(err)
	}
	s := New(st, config.Load())
	if err := s.Handle(context.Background(), wire.Encode(event.Event{ID: "a", Stream: "s", Seq: 1})); err != nil {
		t.Fatal(err)
	}
}
