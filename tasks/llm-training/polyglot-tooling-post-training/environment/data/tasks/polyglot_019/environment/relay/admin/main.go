package main
import("encoding/json";"net/http";"net/http/httptest";"os";"strconv")
func main(){
 m:=http.NewServeMux()
 m.HandleFunc("GET /items/{id}",func(w http.ResponseWriter,r *http.Request){w.Write([]byte("item:"+r.PathValue("id")))})
 out:=[]string{}
 for _,x:=range [][2]string{{"GET","/items/42"},{"HEAD","/items/42"},{"POST","/items/42"},{"GET","/items/a%2Fb"}} {r:=httptest.NewRequest(x[0],x[1],nil);w:=httptest.NewRecorder();m.ServeHTTP(w,r);out=append(out,strconv.Itoa(w.Code)+":"+w.Body.String())}
 json.NewEncoder(os.Stdout).Encode(out)
}
