// Package nowal is the stand-in used when the write-ahead log is compiled out.
package nowal

import "errors"

var ErrUnavailable = errors.New("storage: wal backend not compiled in (build with tag walsync)")
