package manifest

import ("crypto/sha256"; "encoding/hex"; "io"; "os")
type Input struct { Path string `json:"path"`; SHA256 string `json:"sha256"` }
func Digest(path string) (Input,error) { f,err:=os.Open(path); if err!=nil { return Input{},err }; defer f.Close(); h:=sha256.New(); if _,err=io.Copy(h,f); err!=nil { return Input{},err }; return Input{path,hex.EncodeToString(h.Sum(nil))},nil }
