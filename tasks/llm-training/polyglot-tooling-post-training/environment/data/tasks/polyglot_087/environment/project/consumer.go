package main
/*
#cgo CFLAGS: -I${SRCDIR}/generated
#cgo LDFLAGS: -L${SRCDIR}/generated -lvault_ridge
#include "vault_ridge.h"
*/
import "C"
import "fmt"
func main() { fmt.Println(uint64(C.vault_open(42))) }
