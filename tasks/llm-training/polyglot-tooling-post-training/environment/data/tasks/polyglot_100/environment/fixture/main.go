// channel-mark lists the generated registry.
package main

import "fmt"

func main() { for i, c := range registry { fmt.Printf("%d %s %s\n", i, c.Name, c.Summary) } }
