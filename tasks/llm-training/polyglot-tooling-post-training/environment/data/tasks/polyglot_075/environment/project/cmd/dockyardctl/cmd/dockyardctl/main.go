package main
import (
 "fmt"
 "os"
 "example.org/dockyard/cmd/dockyardctl/internal/schema"
)
func main() { if len(os.Args) == 2 && os.Args[1] == "schema" { fmt.Println(schema.Document); return }; fmt.Fprintln(os.Stderr, "usage: dockyardctl schema"); os.Exit(2) }
