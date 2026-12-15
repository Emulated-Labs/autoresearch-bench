package dispatch

import "example.org/pulse/events"

// Fanout sends each event to every registered sink, in registration order.
type Fanout struct { sinks []func(events.Event) }
func (f *Fanout) Register(s func(events.Event)) { f.sinks = append(f.sinks, s) }
func (f *Fanout) Send(e events.Event) { for _, s := range f.sinks { s(e) } }
