// Package schema lists the stream kinds known to the platform.
package schema

import "sort"

type Kind uint8

const (
	KindOrder Kind = iota + 1
	KindPayment
	KindShipment
)

var names = map[Kind]string{KindOrder: "order", KindPayment: "payment", KindShipment: "shipment"}

// Names returns the kind names in sorted order.
func Names() []string {
	out := make([]string, 0, len(names))
	for _, n := range names {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// Name returns the name of k, or "" if unknown.
func Name(k Kind) string { return names[k] }
