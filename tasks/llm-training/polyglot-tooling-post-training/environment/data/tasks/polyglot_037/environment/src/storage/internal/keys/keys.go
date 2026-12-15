// Package keys builds stream keys shared by the storage backends.
package keys

import "strconv"

func Stream(name string, seq uint64) string { return name + "/" + strconv.FormatUint(seq, 10) }
