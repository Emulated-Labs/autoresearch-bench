package main
import ("fmt"; "os")
func main(){if len(os.Args)!=2 || os.Args[1]!="credential" {fmt.Fprintln(os.Stderr,"usage: lantern-credential credential");os.Exit(2)};fmt.Println("fixture-credential")}
