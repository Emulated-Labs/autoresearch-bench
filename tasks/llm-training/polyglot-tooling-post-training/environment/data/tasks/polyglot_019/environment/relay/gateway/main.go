package main
import("encoding/json";"net/http";"net/http/httptest";"os")
func main(){
 m:=http.NewServeMux()
 m.HandleFunc("/static/{name}",func(w http.ResponseWriter,r *http.Request){w.Write([]byte("literal"))})
 m.HandleFunc("example.test/host/{part}",func(w http.ResponseWriter,r *http.Request){w.Write([]byte("host"))})
 paths:=[]string{"http://example.test/static/{name}","http://example.test/static/a", "http://example.test/static/%7Bname%7D", "http://example.test/host/{part}","http://other.test/host/{part}"}
 out:=[]string{}
 for _,p:=range paths {r:=httptest.NewRequest("GET",p,nil); w:=httptest.NewRecorder();m.ServeHTTP(w,r);out=append(out,w.Body.String())}
 json.NewEncoder(os.Stdout).Encode(out)
}
