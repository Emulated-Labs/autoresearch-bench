from pathlib import Path
import os
root=Path('/out/repo'); root.mkdir(parents=True)
graph={'api':[], 'sdk':['api'], 'providers':['api','sdk'], 'server':['api','sdk','providers'], 'agent':['api','sdk'], 'cli':['api','sdk'], 'migration':['api','sdk','providers'], 'tools':['api'], 'integration':['api','sdk','providers','server','agent','migration']}
for name,deps in graph.items():
 d=root/name; d.mkdir()
 mod='module example.org/backup/'+name+'\n\ngo 1.23.0\n\ntoolchain go1.23.'+('9' if name=='migration' else '2')+'\n'
 if deps: mod+='\nrequire (\n'+''.join('\texample.org/backup/'+x+' v0.1.0\n' for x in deps)+')\n\nreplace (\n'+''.join('\texample.org/backup/'+x+' => ../'+x+'\n' for x in deps)+')\n'
 (d/'go.mod').write_text(mod)
 imports='\n'.join('  "example.org/backup/'+x+'"' for x in deps)
 calls='\n'.join('  _ = '+x+'.Name()' for x in deps)
 code='package '+name+'\n'
 if deps: code+='\nimport (\n'+imports+'\n)\n'
 code+='\nfunc Name() string {\n'+calls+'\n  return "'+name+'"\n}\n'
 if name=='api': code+='\ntype Snapshot struct { ID string; Objects []string }\n'
 if name=='sdk': code+='\nfunc Valid(s api.Snapshot) bool { return s.ID != "" }\n'
 if name=='providers': code+='\nfunc Store(s api.Snapshot) bool { return sdk.Valid(s) }\n'
 if name=='migration': code+='\nfunc Upgrade(id string, objects []string) api.Snapshot { return api.Snapshot{ID:id, Objects:objects} }\n'
 (d/(name+'.go')).write_text(code)
 test='package '+name+'\n\nimport "testing"\n\nfunc TestName(t *testing.T) { if Name() != "'+name+'" { t.Fatal("component mismatch") } }\n'
 if name=='integration': test+='\nfunc TestMigrationStorage(t *testing.T) { s := migration.Upgrade("backup-17", []string{"a", "b"}); if !providers.Store(s) || len(s.Objects) != 2 { t.Fatal("migration failed") } }\n'
 if name=='integration': test=test.replace('import "testing"','import ("testing"; "example.org/backup/migration"; "example.org/backup/providers")')
 (d/(name+'_test.go')).write_text(test)
(root/'POLICY.md').write_text('All modules use Go 1.23 language semantics and the approved go1.23.2 toolchain. Run checks with GOTOOLCHAIN=auto and GOPROXY=off. Local module versions are v0.1.0.\n')
(root/'check.sh').write_text('#!/bin/sh\nset -eu\nfor d in api sdk providers server agent cli migration tools integration; do (cd "$d" && go test ./...); done\n')
os.chmod(root/'check.sh',0o755)
for p in root.rglob('*'): os.utime(p,(946684800,946684800))
