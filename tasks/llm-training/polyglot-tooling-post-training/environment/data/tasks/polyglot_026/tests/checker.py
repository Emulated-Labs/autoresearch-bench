import json, os, stat
from pathlib import Path
try:
 p='/app/answer.json'
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 s=os.fstat(fd)
 if not stat.S_ISREG(s.st_mode) or s.st_size>32768: raise ValueError('invalid file')
 with os.fdopen(fd,'rb') as f: raw=f.read(32769)
 def unique(pairs):
  d={}
  for k,v in pairs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 answer=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 names=['amount','audit','calendar','format','golden-render','ledger','ledger-cli','rates','render','report','valuation']
 deps={'amount':[], 'audit':['ledger','valuation'], 'calendar':[], 'format':['amount'], 'golden-render':[], 'ledger':['amount','calendar'], 'ledger-cli':['report','calendar'], 'rates':['amount'], 'render':['format','valuation'], 'report':['audit','render'], 'valuation':['ledger','rates']}
 edges=[['audit','ledger'],['format','amount'],['ledger','amount'],['rates','amount'],['render','format'],['report','render'],['valuation','ledger']]
 order=[]
 while len(order)<len(names):
  order.append(next(n for n in names if n not in order and all(d in order for d in deps[n])))
 expected={'packages':[{'name':n,'path':('tools/' if n=='golden-render' else 'crates/')+n} for n in names], 'ownership':{'outer':[n for n in names if n!='golden-render'],'tool':['golden-render']},'public_edges':edges,'build_order':order}
 if answer != expected: raise ValueError('answer differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"status":"correct"}\n')
except Exception as e:
 print('Invalid answer:',str(e)[:200],flush=True)
