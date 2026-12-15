package storage
import ("os"; "example.org/maint/api")
func Read(path string) (api.Snapshot,error) { b,e:=os.ReadFile(path); if e!=nil{return api.Snapshot{},e}; return api.Decode(b) }
func Write(path string,s api.Snapshot) error { b,e:=api.Encode(s); if e!=nil{return e}; return os.WriteFile(path,b,0600) }
