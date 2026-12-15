package pg

import "testing"

func TestOpen(t *testing.T) {
	if _, err := Open(""); err == nil {
		t.Fatal("expected error")
	}
	if _, err := Open("postgres://x"); err != nil {
		t.Fatal(err)
	}
}
