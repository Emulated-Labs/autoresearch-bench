package main
import ("fmt"; "os"; "example.org/maint/api"; "example.org/maint/config"; "example.org/maint/storage")
func main(){if len(os.Args)!=2 {fmt.Fprintln(os.Stderr,"usage: db-backup FILE");os.Exit(2)};if e:=storage.Write(os.Args[1],api.Snapshot{Database:config.Database(),Records:map[string]string{"status":"ok"}});e!=nil{panic(e)}}
