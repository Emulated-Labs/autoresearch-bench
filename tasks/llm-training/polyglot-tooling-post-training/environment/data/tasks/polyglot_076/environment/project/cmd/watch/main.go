package main
import ("embed"; "encoding/json"; "fmt")
//go:embed index.json
var files embed.FS
func main() { b,e:=files.ReadFile("index.json"); if e!=nil { panic(e) }; var entries []struct { Command string `json:"command"` }; if e=json.Unmarshal(b,&entries); e!=nil { panic(e) }; for _,entry:=range entries { fmt.Println(entry.Command) } }
