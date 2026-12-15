// Command ingestd accepts wire-encoded events and appends them to a store.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"example.com/evtflow/ingest/internal/config"
	"example.com/evtflow/ingest/internal/server"
	"example.com/evtflow/proto/event"
	"example.com/evtflow/proto/wire"
	"example.com/evtflow/storage"
)

func main() {
	selftest := flag.Bool("selftest", false, "append one event and exit")
	flag.Parse()
	cfg := config.Load()
	st, err := storage.Open(cfg.Backend, cfg.Location)
	if err != nil {
		fmt.Fprintln(os.Stderr, "ingestd:", err)
		os.Exit(1)
	}
	srv := server.New(st, cfg)
	if *selftest {
		frame := wire.Encode(event.Event{ID: "self", Stream: "test", Seq: 1})
		if err := srv.Handle(context.Background(), frame); err != nil {
			fmt.Fprintln(os.Stderr, "ingestd:", err)
			os.Exit(1)
		}
		fmt.Println("ok", cfg.Instance)
		return
	}
	fmt.Println("ingestd: backends", storage.Backends())
}
