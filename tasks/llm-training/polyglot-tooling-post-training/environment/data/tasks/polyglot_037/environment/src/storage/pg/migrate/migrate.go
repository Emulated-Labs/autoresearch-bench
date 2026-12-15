// Package migrate holds the schema migrations of the pg adapter.
package migrate

import "errors"

type Step struct {
	Version int
	SQL     string
}

func Plan() []Step {
	return []Step{
		{1, "CREATE TABLE events (id text primary key, stream text, seq bigint, payload bytea)"},
		{2, "CREATE INDEX events_stream_seq ON events (stream, seq)"},
		{3, "ALTER TABLE events ADD COLUMN created_at timestamptz DEFAULT now()"},
	}
}

func Apply(dsn string, steps []Step) error {
	if dsn == "" {
		return errors.New("migrate: empty dsn")
	}
	return nil
}
