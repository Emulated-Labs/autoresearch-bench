package main
import ("fmt"; "os"; "example.org/maint/storage")
func main(){if len(os.Args)!=2 {fmt.Fprintln(os.Stderr,"usage: db-restore FILE");os.Exit(2)};s,e:=storage.Read(os.Args[1]);if e!=nil{panic(e)};fmt.Printf("restored %s (%d records)\n",s.Database,len(s.Records))}
