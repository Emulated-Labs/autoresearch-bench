// Package render writes the legacy dashboard exports.
package render

import (
 "encoding/json"
 "encoding/xml"
 "io"
 "sort"

 "example.org/pulse/collector"
 "example.org/pulse/ledger"
)

// JSON emits the legacy map, whose keys do not include attempt or shard.
func JSON(w io.Writer, c *collector.Collector) error {
 return json.NewEncoder(w).Encode(c.Cases)
}

type junitCase struct {
 XMLName xml.Name `xml:"testcase"`
 Class string `xml:"classname,attr"`
 Name string `xml:"name,attr"`
}
type junitSuite struct {
 XMLName xml.Name `xml:"testsuite"`
 Tests int `xml:"tests,attr"`
 Cases []junitCase `xml:"testcase"`
}

// JUnit is the old dashboard exporter. It emits only successful cases and is
// retained here to help investigate differences with the JSON export.
func JUnit(w io.Writer, c *collector.Collector) error {
 rows := ledger.LegacyRows(c.Cases)
 cases := make([]junitCase, 0, len(rows))
 for _, r := range rows {
  if r.Status == "pass" { cases = append(cases, junitCase{Class:r.Package, Name:r.Test}) }
 }
 sort.Slice(cases, func(i,j int) bool { if cases[i].Class!=cases[j].Class {return cases[i].Class<cases[j].Class}; return cases[i].Name<cases[j].Name })
 return xml.NewEncoder(w).Encode(junitSuite{Tests:len(cases), Cases:cases})
}
