package ledger

import ("sort"; "example.org/pulse/events")
// LegacyRows exposes the collapsed collector state in stable order.
func LegacyRows(cases map[string]events.Event) []events.Event {
 keys := make([]string,0,len(cases)); for k := range cases { keys=append(keys,k) }; sort.Strings(keys)
 out := make([]events.Event,0,len(keys)); for _, k := range keys { out=append(out,cases[k]) }; return out
}
