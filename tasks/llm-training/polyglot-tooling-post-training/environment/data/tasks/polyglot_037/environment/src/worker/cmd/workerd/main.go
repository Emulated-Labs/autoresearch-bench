// Command workerd drains a stream and republishes events.
package main

import (
	"context"
	"fmt"

	"golang.org/x/sync/errgroup"

	"example.com/evtflow/proto/schema"
	"example.com/evtflow/storage"
	"example.com/evtflow/storage/pg"
)

func main() {
	st, _ := storage.Open("memory", "")
	var g errgroup.Group
	g.Go(func() error {
		_, err := st.Read(context.Background(), "orders", 0)
		return err
	})
	if err := g.Wait(); err != nil {
		fmt.Println(err)
	}
	_, _ = pg.Open("postgres://worker")
	fmt.Println("workerd kinds:", schema.Names())
}
