// Package event defines the unit of data that flows through evtflow.
package event

import (
	"errors"
	"strings"
)

// ErrInvalid is returned by Validate for malformed events.
var ErrInvalid = errors.New("event: invalid")

// Event is one record of a named stream.
type Event struct {
	ID      string
	Stream  string
	Seq     uint64
	Payload []byte
}

// Validate reports whether the event may be stored.
func (e Event) Validate() error {
	if e.ID == "" || strings.TrimSpace(e.Stream) == "" {
		return ErrInvalid
	}
	return nil
}
