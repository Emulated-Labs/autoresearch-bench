package wal

import (
	"testing"

	"example.com/evtflow/proto/event"
)

func TestWal(t *testing.T) {
	l := New(t.TempDir())
	if err := l.Append(event.Event{ID: "1", Stream: "s", Seq: 3}); err != nil {
		t.Fatal(err)
	}
	got, err := l.Read("s", 0)
	if err != nil || len(got) != 1 {
		t.Fatal(got, err)
	}
}
