package gateway

import ("fmt"; "io"; "os"; "example.org/pulse/events"; "example.org/pulse/ingest")
// ReadFiles dispatches streams in the order supplied by the caller.
func ReadFiles(paths []string, sink func(events.Event)) error {
 for _, p := range paths {
  f, err := os.Open(p); if err != nil { return err }
  err = ingest.Read(f, sink); closeErr := f.Close()
  if err != nil { return fmt.Errorf("%s: %w", p, err) }; if closeErr != nil { return closeErr }
 }
 return nil
}
var _ io.Reader = (*os.File)(nil)
