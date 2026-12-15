package main
import("crypto/tls";"encoding/json";"io";"net/http";"net/http/httptest";"os")
func main(){
 s:=httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter,r *http.Request){w.Write([]byte("echo"))}))
 s.TLS=&tls.Config{MinVersion:tls.VersionTLS12,MaxVersion:tls.VersionTLS12,CipherSuites:[]uint16{tls.TLS_RSA_WITH_AES_128_GCM_SHA256}}
 s.StartTLS();defer s.Close()
 c:=&http.Client{Transport:&http.Transport{TLSClientConfig:&tls.Config{InsecureSkipVerify:true}}}
 resp,err:=c.Get(s.URL);v:="handshake-failed";if err==nil {b,_:=io.ReadAll(resp.Body);resp.Body.Close();v=string(b)}
 json.NewEncoder(os.Stdout).Encode([]string{v})
}
