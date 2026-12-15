// Command evtgen prints Go constants for every schema kind.
package main

import (
	"fmt"
	"strings"

	"example.com/evtflow/proto/schema"
)

func main() {
	fmt.Println("package kinds")
	for _, n := range schema.Names() {
		fmt.Printf("const Kind%s = %q\n", strings.ToUpper(n[:1])+n[1:], n)
	}
}
