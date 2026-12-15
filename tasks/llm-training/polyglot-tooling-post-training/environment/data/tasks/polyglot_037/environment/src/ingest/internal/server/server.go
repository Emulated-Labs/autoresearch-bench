// Package server handles incoming frames.
package server

import (
	"context"

	"golang.org/x/sync/errgroup"

	"example.com/evtflow/ingest/internal/config"
	"example.com/evtflow/proto/wire"
	"example.com/evtflow/storage"
)

type Server struct {
	st  storage.Store
	cfg config.Config
}

func New(st storage.Store, cfg config.Config) *Server { return &Server{st: st, cfg: cfg} }

// Handle decodes one frame and stores it.
func (s *Server) Handle(ctx context.Context, frame []byte) error {
	e, err := wire.Decode(frame)
	if err != nil {
		return err
	}
	return s.st.Append(ctx, e)
}

// HandleAll processes frames with cfg.Workers goroutines.
func (s *Server) HandleAll(ctx context.Context, frames [][]byte) error {
	var g errgroup.Group
	if s.cfg.Workers > 0 {
		g.SetLimit(s.cfg.Workers)
	}
	for _, f := range frames {
		g.Go(func() error { return s.Handle(ctx, f) })
	}
	return g.Wait()
}
