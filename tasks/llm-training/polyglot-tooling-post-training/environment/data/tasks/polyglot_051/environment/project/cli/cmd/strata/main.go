package main
import ("fmt"; "os"; "example.com/strata/generator")
func main(){ if len(os.Args)>1 && os.Args[1]=="generate" { if len(os.Args)!=4 { panic("generate DIR PLUGINS") };if e:=generator.Generate(os.Args[2],os.Args[3]);e!=nil{panic(e)};return };if e:=generator.Graph("aws,azure").Execute();e!=nil{fmt.Fprintln(os.Stderr,e);os.Exit(1)} }
