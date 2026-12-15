package api
import "encoding/json"
type Snapshot struct { Database string `json:"database"`; Records map[string]string `json:"records"` }
func Encode(s Snapshot) ([]byte,error) { return json.Marshal(s) }
func Decode(b []byte) (Snapshot,error) { var s Snapshot; e:=json.Unmarshal(b,&s); return s,e }
