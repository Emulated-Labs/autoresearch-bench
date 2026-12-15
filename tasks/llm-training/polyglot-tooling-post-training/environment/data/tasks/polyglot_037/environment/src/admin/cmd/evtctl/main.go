// Command evtctl is the admin command-line tool.
package main

import (
	"fmt"
	"os"

	"example.com/evtflow/proto/schema"
	"example.com/evtflow/storage"
	"example.com/evtflow/storage/pg/migrate"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "migrations" {
		for _, s := range migrate.Plan() {
			fmt.Println(s.Version, s.SQL)
		}
		return
	}
	fmt.Println("kinds:", schema.Names(), "backends:", storage.Backends())
}
