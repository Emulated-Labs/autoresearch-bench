package event

import "testing"

func TestValidate(t *testing.T) {
	if err := (Event{ID: "a", Stream: "s"}).Validate(); err != nil {
		t.Fatal(err)
	}
	if err := (Event{Stream: "s"}).Validate(); err == nil {
		t.Fatal("expected error")
	}
}
