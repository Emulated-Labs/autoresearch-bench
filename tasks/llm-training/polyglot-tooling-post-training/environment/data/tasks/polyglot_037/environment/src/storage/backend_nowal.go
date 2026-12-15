//go:build !walsync

package storage

import "example.com/evtflow/storage/nowal"

func init() {
	Register("wal", func(string) (Store, error) { return nil, nowal.ErrUnavailable })
}
