const fs = require('fs');
const schema = JSON.parse(fs.readFileSync('dist/schema.json'));
fs.writeFileSync('dist/index.d.ts', schema.events.map(e => `{ type: '${e.name}'; ${Object.entries(e.fields).map(([k,v])=>`${k}: ${v};`).join(' ')} }`).join(' | ') + '\n');
