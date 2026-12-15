#!/bin/sh
set -eu
cd /app
cat > /tmp/matrix.go <<'GO'
package main
import (
 "bytes"
 "encoding/json"
 "os"
 "github.com/golang/protobuf/jsonpb"
 old "github.com/golang/protobuf/proto"
 "google.golang.org/protobuf/encoding/protojson"
 "google.golang.org/protobuf/proto"
 "google.golang.org/protobuf/types/descriptorpb"
)
type C struct { ID string `json:"id"`; Input json.RawMessage `json:"input"` }
func main() {
 b,e:=os.ReadFile("/app/cases.json"); if e!=nil {panic(e)}
 var cs []C; if e=json.Unmarshal(b,&cs);e!=nil {panic(e)}
 var rows []map[string]any
 for _,c:=range cs {
  var m proto.Message=&descriptorpb.FieldDescriptorProto{}
  if e=protojson.Unmarshal(c.Input,m);e!=nil {panic(e)}
  var buf bytes.Buffer
  if e=(&jsonpb.Marshaler{OrigName:true,EmitDefaults:true}).Marshal(&buf,old.MessageV1(m));e!=nil {panic(e)}
  d,e:=protojson.Marshal(m);if e!=nil {panic(e)}
  p,e:=(protojson.MarshalOptions{UseProtoNames:true,EmitUnpopulated:true}).Marshal(m);if e!=nil {panic(e)}
  row:=map[string]any{"id":c.ID}
  for k,v:=range map[string][]byte{"legacy":buf.Bytes(),"default":d,"compatible":p} {var x any;if e=json.Unmarshal(v,&x);e!=nil {panic(e)};row[k]=x}
  rows=append(rows,row)
 }
 out,e:=json.Marshal(rows);if e!=nil {panic(e)}
 if e=os.WriteFile("/app/answer.json",out,0644);e!=nil {panic(e)}
}
GO
go run /tmp/matrix.go
