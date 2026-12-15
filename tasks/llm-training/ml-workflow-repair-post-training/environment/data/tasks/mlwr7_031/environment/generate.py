import csv, io, json, zipfile, urllib.request, hashlib, os
from fastavro import writer
data=urllib.request.urlopen('https://archive.ics.uci.edu/static/public/222/bank+marketing.zip').read()
assert hashlib.sha256(data).hexdigest()=='e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4'
z=zipfile.ZipFile(io.BytesIO(data)); z=zipfile.ZipFile(io.BytesIO(z.read('bank.zip')))
rows=list(csv.DictReader(io.TextIOWrapper(z.open('bank-full.csv'),encoding='utf8'),delimiter=';'))
os.makedirs('/build/logs',exist_ok=True)
os.makedirs('/build/practice',exist_ok=True)
for v in (1,2,3):
 enum={'type':'enum','name':'Contact','symbols':(['cellular','telephone','unknown'] if v<3 else ['cellular','telephone'])}
 schema={'type':'record','name':'Event','namespace':'bank','fields':[
  {'name':'id','type':'long'}, {'name':'age','type':'int' if v==1 else 'long'},
  {'name':'occupation' if v==3 else 'job','type':'string'}, {'name':'contact','type':enum},
  {'name':'balance','type':'int' if v==1 else 'long'}, {'name':'duration','type':'float' if v==1 else 'double'},
  {'name':'note','type':['null','string'],'default':None},
  {'name':'detail','type':[{'type':'record','name':'Good','fields':[{'name':'count','type':'int'}]}, {'type':'record','name':'Bad','fields':[{'name':'count','type':'long'}]}]}, {'name':'discard','type':'string'}]}
 if v>=2: schema['fields'].insert(4,{'name':'campaign','type':'int'})
 for part in range(4):
  batch=[]
  for i in (range(4100+(v-1)*17,4101+(v-1)*17) if part==3 else range((v-1)*1333+part*444,min((v-1)*1333+(part+1)*444,4000))):
   r=rows[i]; contact=r['contact']
   if v==3 and contact=='unknown': contact='telephone'
   item={'id':i+1,'age':int(r['age']), ('occupation' if v==3 else 'job'):r['job'],'contact':contact,'balance':int(r['balance']) if v==1 else (2**53+i)*(-1 if i%2 else 1),'duration':float(r['duration'])+(i%13)/10,'note':None if i%4==0 else r['marital']+' '+r['education'], 'detail':('bank.Bad' if i%17==0 else 'bank.Good',{'count': int(r['campaign'])}), 'discard':r['poutcome']}
   if v>=2:item['campaign']=int(r['campaign'])
   batch.append(item)
  with open(('/build/practice/%d.avro'%v) if part==3 else ('/build/logs/%d-%d.avro'%(v,part)),'wb') as f: writer(f,schema,batch,sync_marker=bytes([v,part])*8)
reader={'type':'record','name':'Event','namespace':'bank','fields':[
 {'name':'id','type':'long'}, {'name':'age','type':'double'}, {'name':'occupation','aliases':['job'],'type':'string'},
 {'name':'contact','type':{'type':'enum','name':'Contact','symbols':['cellular','telephone','other'],'default':'other'}},
 {'name':'campaign','type':'long','default':-1}, {'name':'balance','type':'double'}, {'name':'duration','type':'double'},
 {'name':'note','type':['null','bytes'],'default':None},
 {'name':'detail','type':[{'type':'record','name':'Good','fields':[{'name':'count','type':'long'}]}, {'type':'record','name':'Bad','fields':[{'name':'count','type':'int'}]}]}, {'name':'source','type':'string','default':'bank'}]}
with open('/build/reader.avsc','w') as f: json.dump(reader,f,indent=2)
