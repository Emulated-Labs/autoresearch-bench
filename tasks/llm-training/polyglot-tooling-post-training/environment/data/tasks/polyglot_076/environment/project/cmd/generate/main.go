package main

import (
 "encoding/json"
 "fmt"
 "os"
 "path/filepath"
 "sort"
)
type Manifest struct { Command string `json:"command"`; Description string `json:"description"`; Version int `json:"version"` }
func must(err error) { if err != nil { panic(err) } }
func main() {
 if len(os.Args) != 3 { panic("usage: generate manifest SPEC | index DIR") }
 switch os.Args[1] {
 case "manifest":
  b,e:=os.ReadFile(os.Args[2]); must(e); var m Manifest; must(json.Unmarshal(b,&m)); b,e=json.Marshal(m); must(e)
  p:=filepath.Join("generated",filepath.Base(filepath.Dir(os.Args[2]))+".json"); must(os.MkdirAll("generated",0755)); must(os.WriteFile(p,append(b,'\n'),0644))
 case "index":
  names,e:=filepath.Glob(filepath.Join(os.Args[2],"*.json")); must(e); var ms []Manifest
  for _,p:=range names { b,e:=os.ReadFile(p); must(e); var m Manifest; must(json.Unmarshal(b,&m)); ms=append(ms,m) }
  sort.Slice(ms,func(i,j int) bool { return ms[i].Command < ms[j].Command }); b,e:=json.Marshal(ms); must(e)
  must(os.MkdirAll("cmd/watch",0755)); must(os.WriteFile("cmd/watch/index.json",append(b,'\n'),0644))
 default: fmt.Fprintln(os.Stderr,"unknown mode"); os.Exit(2)
 }
}
