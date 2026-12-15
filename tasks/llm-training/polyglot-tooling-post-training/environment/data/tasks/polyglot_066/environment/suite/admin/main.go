package main
import ("fmt"; "os"; "example.org/maint/config"; "example.org/maint/storage")
func main(){if len(os.Args)==3 && os.Args[1]=="inspect" {s,e:=storage.Read(os.Args[2]); if e!=nil {fmt.Fprintln(os.Stderr,e);os.Exit(1)}; fmt.Printf("%s: %d records\n",s.Database,len(s.Records));return};fmt.Println("dbctl:",config.Database())}
