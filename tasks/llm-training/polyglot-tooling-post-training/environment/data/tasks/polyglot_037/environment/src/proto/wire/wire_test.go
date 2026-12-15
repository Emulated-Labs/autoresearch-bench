package wire

import (
	"bytes"
	"testing"

	"example.com/evtflow/proto/event"
)

func TestRoundTrip(t *testing.T) {
	in := event.Event{ID: "e1", Stream: "orders", Seq: 7, Payload: []byte("hi")}
	out, err := Decode(Encode(in))
	if err != nil || out.ID != in.ID || out.Seq != 7 || !bytes.Equal(out.Payload, in.Payload) {
		t.Fatalf("got %v %v", out, err)
	}
}
