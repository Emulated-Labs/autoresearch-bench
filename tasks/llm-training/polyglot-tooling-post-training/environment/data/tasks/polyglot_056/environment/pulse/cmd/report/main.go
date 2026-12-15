package main

import (
 "flag"
 "log"
 "os"

 "example.org/pulse/collector"
 "example.org/pulse/gateway"
 "example.org/pulse/render"
)

func main() {
 format := flag.String("format", "json", "export format: json or junit")
 flag.Parse()
 c := collector.New()
 if err := gateway.ReadFiles(flag.Args(), c.Add); err != nil { log.Fatal(err) }
 var err error
 switch *format {
 case "json": err = render.JSON(os.Stdout,c)
 case "junit": err = render.JUnit(os.Stdout,c)
 default: log.Fatalf("unknown format %q", *format)
 }
 if err != nil { log.Fatal(err) }
}
