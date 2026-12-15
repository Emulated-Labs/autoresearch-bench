#!/bin/bash
set -eu
cd /app/repo
./node_modules/.bin/graphql-codegen --config codegen.yml >/dev/null
node <<'NODE'
const fs = require('fs'), crypto = require('crypto'), {parse, visit} = require('graphql');
const root='packages/';
function files(dir) {return fs.readdirSync(dir,{withFileTypes:true}).flatMap(d=>d.isDirectory()?files(dir+'/'+d.name):d.name.endsWith('.graphql')?[dir+'/'+d.name]:[])}
const all=[...files(root+'sdk/operations'),...files(root+'fragments-common'),...files(root+'fragments-voyage')];
const defs=new Map(), operations=[];
for (const path of all) for (const d of parse(fs.readFileSync(path,'utf8')).definitions) {
 if (d.kind==='FragmentDefinition') defs.set(d.name.value,{d,path});
 if (d.kind==='OperationDefinition') operations.push({d,path});
}
const manifest=JSON.parse(fs.readFileSync('packages/sdk/src/gql/persisted-documents.json'));
const hashes={}; for(const [hash,doc] of Object.entries(manifest)) for(const d of parse(doc).definitions) if(d.kind==='OperationDefinition') hashes[d.name.value]=hash;
const results=operations.map(({d,path})=>{
 let used=new Set([path]), seen=new Set();
 function collect(node) {visit(node,{FragmentSpread(n){let name=n.name.value;if(!seen.has(name)){seen.add(name);let f=defs.get(name);if(!f) throw Error(name);used.add(f.path);collect(f.d)}}})}
 collect(d);
 return {operation:d.name.value,inputs:[...used].sort().map(path=>({path,sha256:crypto.createHash('sha256').update(fs.readFileSync(path)).digest('hex')})),hash:hashes[d.name.value]};
}).sort((a,b)=>a.operation.localeCompare(b.operation));
fs.writeFileSync('/app/answer.json',JSON.stringify({operations:results},null,2)+'\n');
NODE
