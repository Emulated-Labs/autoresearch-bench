// Package wire encodes events as length-prefixed frames.
package wire

import (
	"encoding/binary"
	"errors"

	"example.com/evtflow/proto/event"
)

var ErrShort = errors.New("wire: short frame")

func putString(b []byte, s string) []byte {
	b = binary.AppendUvarint(b, uint64(len(s)))
	return append(b, s...)
}

// Encode serialises e.
func Encode(e event.Event) []byte {
	b := putString(nil, e.ID)
	b = putString(b, e.Stream)
	b = binary.AppendUvarint(b, e.Seq)
	b = binary.AppendUvarint(b, uint64(len(e.Payload)))
	return append(b, e.Payload...)
}

func getString(b []byte) (string, []byte, error) {
	n, k := binary.Uvarint(b)
	if k <= 0 || uint64(len(b)-k) < n {
		return "", nil, ErrShort
	}
	return string(b[k : k+int(n)]), b[k+int(n):], nil
}

// Decode parses a frame produced by Encode.
func Decode(b []byte) (event.Event, error) {
	var e event.Event
	var err error
	if e.ID, b, err = getString(b); err != nil {
		return e, err
	}
	if e.Stream, b, err = getString(b); err != nil {
		return e, err
	}
	seq, k := binary.Uvarint(b)
	if k <= 0 {
		return e, ErrShort
	}
	e.Seq, b = seq, b[k:]
	n, k := binary.Uvarint(b)
	if k <= 0 || uint64(len(b)-k) < n {
		return e, ErrShort
	}
	e.Payload = append([]byte(nil), b[k:k+int(n)]...)
	return e, nil
}
