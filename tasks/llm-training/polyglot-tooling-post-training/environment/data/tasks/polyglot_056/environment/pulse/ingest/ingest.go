package ingest
import ("bufio"; "encoding/json"; "io"; "example.org/pulse/events")
func Read(r io.Reader, f func(events.Event)) error { s:=bufio.NewScanner(r); for s.Scan() { var e events.Event; if err:=json.Unmarshal(s.Bytes(),&e); err!=nil{return err}; f(e) }; return s.Err() }
