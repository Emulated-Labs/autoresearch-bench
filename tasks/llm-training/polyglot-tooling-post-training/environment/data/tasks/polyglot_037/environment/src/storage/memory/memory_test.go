package memory

import (
	"testing"

	"example.com/evtflow/proto/event"
)

func TestAppendDedup(t *testing.T) {
	l := New()
	e := event.Event{ID: "1", Stream: "s", Seq: 1}
	_ = l.Append(e)
	_ = l.Append(e)
	if n := len(l.Read("s", 0)); n != 1 {
		t.Fatalf("got %d", n)
	}
}
