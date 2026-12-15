import os, pathlib, zipfile, json
root=pathlib.Path('/out'); proxy=root/'proxy'; src=root/'repo'; prefix='example.com/field/'
mods={
'protocol':('v1.2.0',{}, {'message.go':'package protocol\ntype Request struct { Device string; Profile string }\ntype Response struct { Device string; Applied bool }\n'}),
'sdk':('v1.1.0',{'protocol':'v1.2.0'},{'adapter.go':'package sdk\nimport "example.com/field/protocol"\ntype Adapter interface { Apply(protocol.Request) (protocol.Response,error) }\n'}),
'encoding':('v1.3.0',{'protocol':'v1.2.0'},{'wire.go':'package encoding\nimport ("encoding/json"; "example.com/field/protocol")\nfunc Encode(r protocol.Request) ([]byte,error) { return json.Marshal(r) }\n'}),
'linuxbus':('v1.0.0',{}, {'bus.go':'package linuxbus\nfunc Open() string { return "udev" }\n'}),
'winbus':('v1.4.0',{}, {'bus.go':'package winbus\nfunc Open() string { return "setupapi" }\n'}),
'hardware':('v1.7.2',{'winbus':'v1.4.0'},{'probe/probe.go':'package probe\nimport "example.com/field/winbus"\nfunc Device() string { return winbus.Open() }\n'}),
'simulator':('v1.2.1',{'sdk':'v1.1.0','protocol':'v1.2.0','encoding':'v1.3.0'},{'sim.go':'package simulator\nimport ("example.com/field/protocol"; "example.com/field/encoding"; "example.com/field/sdk")\ntype Adapter struct{}\nvar _ sdk.Adapter = Adapter{}\nfunc (Adapter) Apply(r protocol.Request)(protocol.Response,error) { _,e:=encoding.Encode(r); return protocol.Response{Device:r.Device,Applied:e==nil},e }\n'}),
'linuxadapter':('v1.5.0',{'sdk':'v1.1.0','protocol':'v1.2.0','linuxbus':'v1.0.0'},{'adapter_linux.go':'package linuxadapter\nimport ("example.com/field/sdk"; "example.com/field/protocol"; "example.com/field/linuxbus")\ntype Adapter struct{}\nvar _ sdk.Adapter=Adapter{}\nfunc (Adapter) Apply(r protocol.Request)(protocol.Response,error){ _=linuxbus.Open(); return protocol.Response{Device:r.Device,Applied:true},nil }\n'}),
'windowsadapter':('v1.5.0',{'sdk':'v1.1.0','protocol':'v1.2.0'},{'adapter_windows.go':'package windowsadapter\nimport ("example.com/field/sdk"; "example.com/field/protocol")\ntype Adapter struct{}\nvar _ sdk.Adapter=Adapter{}\nfunc (Adapter) Apply(r protocol.Request)(protocol.Response,error){ return protocol.Response{Device:r.Device,Applied:true},nil }\n','hardware_windows.go':'//go:build hardware\n\npackage windowsadapter\nimport "example.com/field/hardware/probe"\nfunc HardwareDevice() string { return probe.Device() }\n'}),
}
# Added to the fixture generator before its releases are assembled.
mods['protocol'][1]['github.com/google/uuid']='v1.3.0'
mods['protocol'][2]['identity.go']='''package protocol
import (
 "fmt"
 "github.com/google/uuid"
)
// ParseDevice validates the stable device identifier carried over the wire.
func ParseDevice(s string) (uuid.UUID,error) { id,e:=uuid.Parse(s); if e!=nil { return uuid.Nil,fmt.Errorf("device identifier: %w",e) }; return id,nil }
'''
mods['protocol'][2]['validate.go']='''package protocol
import "fmt"
func (r Request) Validate() error { if _,err:=ParseDevice(r.Device); err!=nil{return err}; if r.Profile=="" {return fmt.Errorf("profile is required")}; return nil }
'''
mods['sdk'][2]['executor.go']='''package sdk
import (
 "context"
 "fmt"
 "example.com/field/protocol"
)
// Execute validates input and checks cancellation before invoking an adapter.
func Execute(ctx context.Context, a Adapter, r protocol.Request) (protocol.Response,error) {
 if err:=r.Validate(); err!=nil {return protocol.Response{},err}
 select { case <-ctx.Done(): return protocol.Response{},ctx.Err(); default: }
 result,err:=a.Apply(r); if err!=nil{return result,fmt.Errorf("apply profile: %w",err)}; return result,nil
}
'''
mods['sdk'][2]['inventory/inventory.go']='''package inventory
import "sync"
// Inventory tracks the last applied profile for each device.
type Inventory struct { mu sync.Mutex; devices map[string]string }
func New() *Inventory { return &Inventory{devices:make(map[string]string)} }
func (i *Inventory) Set(device,profile string) { i.mu.Lock(); defer i.mu.Unlock(); i.devices[device]=profile }
func (i *Inventory) Get(device string) (string,bool) { i.mu.Lock(); defer i.mu.Unlock(); p,ok:=i.devices[device]; return p,ok }
'''
mods['encoding'][1]['github.com/google/uuid']='v1.6.0'
mods['encoding'][2]['identity.go']='''package encoding
import "github.com/google/uuid"
func NewRequestID() string { return uuid.NewString() }
'''
mods['hardware'][1]['github.com/google/uuid']='v1.5.0'
mods['hardware'][2]['probe/probe.go']='''package probe
import (
 "github.com/google/uuid"
 "example.com/field/winbus"
)
func Device() string { return winbus.Open() }
func DeviceID() string { return uuid.NewString() }
'''
mods['simulator'][2]['sim.go']='''package simulator
import (
 "example.com/field/protocol"
 "example.com/field/encoding"
 "example.com/field/sdk"
 "example.com/field/sdk/inventory"
)
type Adapter struct{ Inventory *inventory.Inventory }
var _ sdk.Adapter = Adapter{}
func (a Adapter) Apply(r protocol.Request)(protocol.Response,error) {
 _,e:=encoding.Encode(r); if e!=nil{return protocol.Response{},e}; if a.Inventory!=nil {a.Inventory.Set(r.Device,r.Profile)}; return protocol.Response{Device:r.Device,Applied:true},nil
}
'''
mods['linuxadapter'][2]['inventory.go']='''//go:build linux

package linuxadapter
import "example.com/field/sdk/inventory"
func NewInventory() *inventory.Inventory { return inventory.New() }
'''
mods['windowsadapter'][2]['inventory.go']='''//go:build windows

package windowsadapter
import "example.com/field/sdk/inventory"
func NewInventory() *inventory.Inventory { return inventory.New() }
'''

mods['profiles']=('v1.4.0',{}, {
 'profile.go':'''package profiles
import (
 "fmt"
 "strings"
)
// Normalize identifies a configuration profile consistently across adapters.
func Normalize(name string) (string,error) {
 name=strings.TrimSpace(strings.ToLower(name))
 if name=="" {return "",fmt.Errorf("profile is required")}
 for _,r:=range name {if !(r>='a' && r<='z' || r>='0' && r<='9' || r=='-') {return "",fmt.Errorf("invalid profile %q",name)}}
 return name,nil
}
''',
 'policy/policy.go':'''package policy
import "example.com/field/profiles"
// Allowed checks profile syntax before a platform adapter touches a device.
func Allowed(name string) bool { _,err:=profiles.Normalize(name); return err==nil }
''',
})
mods['telemetry']=('v1.2.0',{}, {
 'events/events.go':'''package events
import "sync"
// Recorder keeps counters for completed provisioning attempts.
type Recorder struct { mu sync.Mutex; counts map[string]int }
func New() *Recorder { return &Recorder{counts:make(map[string]int)} }
func (r *Recorder) Record(outcome string) {r.mu.Lock(); defer r.mu.Unlock(); r.counts[outcome]++}
func (r *Recorder) Count(outcome string) int {r.mu.Lock(); defer r.mu.Unlock(); return r.counts[outcome]}
''',
})
mods['sdk'][1]['profiles']='v1.1.0'
mods['sdk'][1]['telemetry']='v1.2.0'
mods['sdk'][2]['executor.go']=mods['sdk'][2]['executor.go'].replace(' "example.com/field/protocol"',' "example.com/field/protocol"\n "example.com/field/profiles"') .replace(' select { case <-ctx.Done():', ' normalized,err:=profiles.Normalize(r.Profile); if err!=nil {return protocol.Response{},err}; r.Profile=normalized\n select { case <-ctx.Done():')
mods['sdk'][2]['inventory/inventory.go']=mods['sdk'][2]['inventory/inventory.go'].replace('import "sync"','import ("sync"; "example.com/field/telemetry/events")').replace('devices map[string]string }','devices map[string]string; Events *events.Recorder }').replace('devices:make(map[string]string)}','devices:make(map[string]string),Events:events.New()}').replace('i.devices[device]=profile }','i.devices[device]=profile; i.Events.Record("applied") }')
mods['linuxadapter'][1]['profiles']='v1.2.0'
mods['linuxadapter'][2]['adapter_linux.go']=mods['linuxadapter'][2]['adapter_linux.go'].replace('"example.com/field/linuxbus")','"example.com/field/linuxbus"; "example.com/field/profiles/policy"; "fmt")').replace('_=linuxbus.Open(); return','if !policy.Allowed(r.Profile) {return protocol.Response{},fmt.Errorf("invalid profile")}; _=linuxbus.Open(); return')
mods['windowsadapter'][1]['profiles']='v1.1.0'
mods['windowsadapter'][2]['adapter_windows.go']=mods['windowsadapter'][2]['adapter_windows.go'].replace('"example.com/field/protocol")','"example.com/field/protocol"; "example.com/field/profiles/policy"; "fmt")').replace('return protocol.Response{Device:r.Device,Applied:true},nil', 'if !policy.Allowed(r.Profile) {return protocol.Response{},fmt.Errorf("invalid profile")}; return protocol.Response{Device:r.Device,Applied:true},nil')
mods['simulator'][1]['profiles']='v1.4.0'
mods['simulator'][2]['sim.go']=mods['simulator'][2]['sim.go'].replace(' "example.com/field/sdk/inventory"',' "example.com/field/sdk/inventory"\n "example.com/field/profiles/policy"\n "fmt"').replace(' _,e:=encoding.Encode(r);',' if !policy.Allowed(r.Profile) {return protocol.Response{},fmt.Errorf("invalid profile")}; _,e:=encoding.Encode(r);')
mods['hardware'][1]['profiles']='v1.4.0'
mods['hardware'][2]['probe/probe.go']=mods['hardware'][2]['probe/probe.go'].replace(' "example.com/field/winbus"',' "example.com/field/winbus"\n "example.com/field/profiles/policy"').replace('func DeviceID()', 'func Supports(profile string) bool {return policy.Allowed(profile)}\nfunc DeviceID()')

for name,(ver,deps,files) in mods.items():
 mod=prefix+name; gomod='module '+mod+'\n\ngo 1.23\n'
 if deps: gomod+='\nrequire (\n'+''.join('\t'+(k if '.' in k else prefix+k)+' '+v+'\n' for k,v in deps.items())+')\n'
 files={'go.mod':gomod,**files}; d=src/name; d.mkdir(parents=True)
 for p,s in files.items():
  f=d/p; f.parent.mkdir(parents=True,exist_ok=True); f.write_text(s)
 target=proxy/mod/'@v'; target.mkdir(parents=True)
 (target/(ver+'.mod')).write_text(gomod); (target/(ver+'.info')).write_text(json.dumps({'Version':ver,'Time':'2024-01-01T00:00:00Z'})); (target/'list').write_text(ver+'\n')
 with zipfile.ZipFile(target/(ver+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
  for p,s in sorted(files.items()):
   zi=zipfile.ZipInfo(mod+'@'+ver+'/'+p,(2024,1,1,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED; zi.external_attr=0o644<<16; z.writestr(zi,s)
# Supported older profile releases remain in the offline proxy.
name='profiles'; mod=prefix+name; d=proxy/mod/'@v'
for ver in ('v1.1.0','v1.2.0'):
 files={str(f.relative_to(src/name)):f.read_text() for f in (src/name).rglob('*.go')}
 files['go.mod']=(src/name/'go.mod').read_text()
 (d/(ver+'.mod')).write_text(files['go.mod']); (d/(ver+'.info')).write_text(json.dumps({'Version':ver,'Time':'2024-01-01T00:00:00Z'}))
 with zipfile.ZipFile(d/(ver+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
  for p,contents in sorted(files.items()):
   zi=zipfile.ZipInfo(mod+'@'+ver+'/'+p,(2024,1,1,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED; zi.external_attr=0o644<<16; z.writestr(zi,contents)
(d/'list').write_text('v1.1.0\nv1.2.0\nv1.4.0\n')
# Earlier and later hardware releases expose incompatible APIs.
name='hardware'; mod=prefix+name
for ver in ('v1.6.0','v1.8.0'):
 d=proxy/mod/'@v'; files={'go.mod':(src/name/'go.mod').read_text(), 'probe/probe.go':'package probe\nfunc LegacyDevice() string { return "legacy" }\n'}
 (d/(ver+'.mod')).write_text(files['go.mod']); (d/(ver+'.info')).write_text(json.dumps({'Version':ver,'Time':'2024-01-01T00:00:00Z'}))
 with zipfile.ZipFile(d/(ver+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
  for p,contents in sorted(files.items()):
   zi=zipfile.ZipInfo(mod+'@'+ver+'/'+p,(2024,1,1,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED; zi.external_attr=0o644<<16; z.writestr(zi,contents)
(d/'list').write_text('v1.6.0\nv1.7.2\nv1.8.0\n')
(src/'go.work').write_text('go 1.23\n\nuse (\n'+''.join('\t./'+n+'\n' for n in mods if n!='hardware')+')\n')
for name,imports in {'daemon':['simulator'], 'operator':['protocol','encoding']}.items():
 d=src/name;d.mkdir(); (d/'go.mod').write_text('module '+prefix+name+'\n\ngo 1.23\n\nrequire (\n'+''.join('\t'+prefix+x+' '+mods[x][0]+'\n' for x in imports)+')\n'); (d/'main.go').write_text('package main\nimport (\n'+''.join('\t_ "'+prefix+x+'"\n' for x in imports)+')\nfunc main() {}\n'); (src/'go.work').write_text((src/'go.work').read_text().replace(')\n','\t./'+name+'\n)\n'))
(src/'simulator'/'sim_test.go').write_text('''package simulator
import (
 "context"
 "testing"
 "example.com/field/protocol"
 "example.com/field/sdk"
 "example.com/field/sdk/inventory"
)
func TestProvisioning(t *testing.T) {
 inv:=inventory.New(); r:=protocol.Request{Device:"e4c47fd6-8766-4e43-a2c1-7c59652925e3",Profile:"secure"}
 got,err:=sdk.Execute(context.Background(),Adapter{Inventory:inv},r); if err!=nil || !got.Applied {t.Fatal(got,err)}
 if p,ok:=inv.Get(r.Device); !ok || p!=r.Profile {t.Fatal(p,ok)}
 r.Device="bad"; if _,err=sdk.Execute(context.Background(),Adapter{Inventory:inv},r); err==nil {t.Fatal("invalid id accepted")}
}
''')
(src/'protocol'/'protocol_test.go').write_text('''package protocol
import "testing"
func TestValidation(t *testing.T) { for _,x:=range []string{"", "not-a-device"} {if (Request{Device:x,Profile:"p"}).Validate()==nil {t.Fatal(x)}} }
''')
(src/'daemon'/'go.mod').write_text('module example.com/field/daemon\n\ngo 1.23\n\nrequire (\n example.com/field/protocol v1.2.0\n example.com/field/sdk v1.1.0\n example.com/field/simulator v1.2.1\n)\n')
(src/'daemon'/'main.go').write_text('''package main
import (
 "encoding/json"
 "log"
 "net/http"
 "example.com/field/protocol"
 "example.com/field/sdk"
 "example.com/field/sdk/inventory"
 "example.com/field/simulator"
)
func handler(a sdk.Adapter) http.Handler {
 mux:=http.NewServeMux()
 mux.HandleFunc("/provision",func(w http.ResponseWriter,r *http.Request) {
  if r.Method!=http.MethodPost {http.Error(w,"method",http.StatusMethodNotAllowed);return}
  defer r.Body.Close(); var req protocol.Request
  if err:=json.NewDecoder(http.MaxBytesReader(w,r.Body,4096)).Decode(&req);err!=nil {http.Error(w,"request",400);return}
  result,err:=sdk.Execute(r.Context(),a,req); if err!=nil {http.Error(w,err.Error(),400);return}; w.Header().Set("Content-Type","application/json"); _=json.NewEncoder(w).Encode(result)
 }); return mux
}
func main(){ log.Fatal(http.ListenAndServe("127.0.0.1:8090",handler(simulator.Adapter{Inventory:inventory.New()}))) }
''')
(src/'daemon'/'main_test.go').write_text('''package main
import (
 "bytes"
 "net/http/httptest"
 "testing"
 "example.com/field/simulator"
)
func TestProvision(t *testing.T) {
 req:=httptest.NewRequest("POST","/provision",bytes.NewBufferString(`{"Device":"e4c47fd6-8766-4e43-a2c1-7c59652925e3","Profile":"default"}`)); w:=httptest.NewRecorder()
 handler(simulator.Adapter{}).ServeHTTP(w,req); if w.Code!=200 {t.Fatal(w.Code,w.Body.String())}
}
''')
(src/'operator'/'main.go').write_text('''package main
import (
 "bytes"
 "flag"
 "fmt"
 "io"
 "net/http"
 "os"
 "example.com/field/protocol"
 "example.com/field/encoding"
)
func main() {
 endpoint:=flag.String("endpoint","http://127.0.0.1:8090/provision","provisioning endpoint")
 device:=flag.String("device","","device UUID"); profile:=flag.String("profile","default","configuration profile"); flag.Parse()
 req:=protocol.Request{Device:*device,Profile:*profile}; if err:=req.Validate();err!=nil{fmt.Fprintln(os.Stderr,err);os.Exit(2)}
 b,err:=encoding.Encode(req);if err!=nil{panic(err)}; resp,err:=http.Post(*endpoint,"application/json",bytes.NewReader(b));if err!=nil{panic(err)};defer resp.Body.Close();_,_=io.Copy(os.Stdout,resp.Body)
 if resp.StatusCode!=200 {os.Exit(1)}
}
''')
package=src/'deployment'; package.mkdir()
(package/'releases.json').write_text(json.dumps({'daemon':'1.0.0','operator':'1.0.0','linux_adapter':'1.5.0','windows_adapter':'1.5.0','simulator':'1.2.1'},indent=2)+'\n')
(package/'README.md').write_text('The daemon exposes POST /provision. The operator sends a device UUID and profile. Platform adapters and the simulator are separately versioned modules; release archives are available in the local module proxy.\n')
for p in root.rglob('*'): os.utime(p,(1704067200,1704067200),follow_symlinks=False)
