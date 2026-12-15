package retry

import "example.org/pulse/events"
// LastFinished selects the greatest attempt number in an ordered stream.
func LastFinished(es []events.Event) (events.Event,bool) { var last events.Event; ok:=false; for _,e:=range es { if e.Kind=="finish" && (!ok || e.Attempt>last.Attempt) { last=e; ok=true } }; return last,ok }
