package storage

import ("encoding/json"; "io"; "example.org/pulse/events")
// Write emits one event per line for later replay.
func Write(w io.Writer, es []events.Event) error { enc:=json.NewEncoder(w); for _,e:=range es { if err:=enc.Encode(e); err!=nil { return err } }; return nil }
