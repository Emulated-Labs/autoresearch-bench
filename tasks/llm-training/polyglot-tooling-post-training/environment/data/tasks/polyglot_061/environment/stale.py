import json
lines=open('/src/go.mod').read().splitlines()
modules=[]
for line in lines:
 s=line.strip().split()
 if len(s)>=2 and (s[1].startswith('v') and '.' in s[0]): modules.append({'module':s[0], 'version':s[1]})
with open('/stale.json','w') as f: json.dump({'version':'devel','modules':modules},f,sort_keys=True,separators=(',',':'))
