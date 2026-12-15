import json,zipfile,pathlib
P=pathlib.Path('/out/proxy/example.org')
def mod(name,ver,requires='',src='',extra=''):
 p=P/name/'@v'; p.mkdir(parents=True,exist_ok=True); path='example.org/'+name
 gm=f'module {path}\n\ngo 1.22\n'+requires+extra
 (p/(ver+'.mod')).write_text(gm); (p/(ver+'.info')).write_text(json.dumps({'Version':ver,'Time':'2024-01-01T00:00:00Z'}))
 with zipfile.ZipFile(p/(ver+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for n,s in [('go.mod',gm),(name.split('/')[0]+'.go',src)]:
   zi=zipfile.ZipInfo(path+'@'+ver+'/'+n,(2024,1,1,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED; z.writestr(zi,s)
versions={'geokit':['v1.2.0','v1.3.1','v1.4.0','v1.4.2','v1.5.0-rc.1'],'stationdb/v2':['v2.0.0','v2.1.0','v2.1.3','v2.2.0'],'unitfmt':['v0.7.0','v0.8.0','v0.9.0','v0.9.1']}
for v in versions['geokit']:
 src='package geokit\nfunc Offset(longitude float64) float64 { return '+('-longitude' if v in ('v1.3.1','v1.4.0') else 'longitude')+' / 15 }\n'
 extra='\nretract (\n v1.2.0 // obsolete coordinates\n v1.3.1 // security issue\n v1.4.0 // western longitude sign error\n v1.5.0-rc.1 // unstable preview\n)\n' if v in ('v1.4.2','v1.5.0-rc.1') else ''
 mod('geokit',v,src=src,extra=extra)
for v in versions['unitfmt']:
 n='Clock' if v in ('v0.9.0','v0.9.1') else 'Time'
 mod('unitfmt',v,src=f'package unitfmt\nimport "fmt"\nfunc {n}(x float64) string {{ return fmt.Sprintf("%.2f", x) }}\n')
for v in versions['stationdb/v2']:
 modern=v in ('v2.1.3','v2.2.0')
 req='require (\n example.org/geokit '+('v1.4.2' if modern else 'v1.3.1')+'\n example.org/unitfmt '+('v0.9.0' if modern else 'v0.8.0')+'\n)\n'
 src='package stationdb\nimport "example.org/geokit"\nfunc Tide(lon float64) float64 { return 12 + geokit.Offset(lon)'+('' if modern else ' * -1')+' }\n'
 mod('stationdb/v2',v,req,src)
for n,vs in versions.items(): (P/n/'@v'/'list').write_text('\n'.join(vs)+'\n')
a=pathlib.Path('/out/app'); a.mkdir(parents=True)
(a/'go.mod').write_text('module example.org/tidewatch\n\ngo 1.22\n\nrequire (\n example.org/stationdb/v2 v2.1.0\n example.org/unitfmt v0.8.0\n)\nexclude example.org/geokit v1.3.1\n')
(a/'main.go').write_text('package main\nimport ("fmt"; "os"; "strconv"; "example.org/stationdb/v2"; "example.org/unitfmt")\nfunc main() { lon,_:=strconv.ParseFloat(os.Args[1],64); fmt.Println(unitfmt.Time(stationdb.Tide(lon))) }\n')
(a/'main_test.go').write_text('package main\nimport ("testing"; "example.org/stationdb/v2")\nfunc TestEast(t *testing.T) { if stationdb.Tide(30) != 14 { t.Fatal("east") } }\n')
(a/'stations.csv').write_text('longitude,expected\n30,14.00\n-75,7.00\n172.5,23.50\n')
