package collector
import "example.org/pulse/events"
// Collector maintains the legacy, last-write-wins view.
type Collector struct { Cases map[string]events.Event }
func New() *Collector { return &Collector{Cases: make(map[string]events.Event)} }
func (c *Collector) Add(e events.Event) { if e.Kind == "finish" { c.Cases[e.Package+"/"+e.Test] = e } }
