const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '../..');
const schema = path.join(root, 'packages/schema');
const out = path.join(root, 'packages/client/generated/client');
const catalog = JSON.parse(fs.readFileSync(path.join(schema, 'catalog.json'), 'utf8'));
fs.mkdirSync(out, {recursive:true});
let declarations = [];
for (const file of catalog.imports) {
  const def = JSON.parse(fs.readFileSync(path.join(schema,file),'utf8'));
  const lines = def.fields.map(f => `  ${f.name}: ${f.type};`).join('\n');
  const stem = path.basename(file,'.json');
  fs.writeFileSync(path.join(out,stem+'.ts'), `export interface ${def.name} {\n${lines}\n}\n`);
  declarations.push(`export type { ${def.name} } from './${stem}';`);
}
fs.writeFileSync(path.join(out,'index.ts'), declarations.join('\n') + `\nexport interface ServiceClient { endpoint: string }\nexport function createClient(endpoint: string): ServiceClient { return { endpoint }; }\n`);
