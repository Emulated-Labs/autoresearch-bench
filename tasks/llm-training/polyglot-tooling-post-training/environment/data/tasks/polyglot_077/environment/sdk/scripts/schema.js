const fs = require('fs'), crypto = require('crypto');
const obj = JSON.parse(fs.readFileSync('schema/events.json'));
function canon(x) { if (Array.isArray(x)) return x.map(canon); if (x && typeof x === 'object') return Object.fromEntries(Object.keys(x).sort().map(k => [k, canon(x[k])])); return x; }
const text = JSON.stringify(canon(obj));
const hash = crypto.createHash('sha256').update(text).digest('hex');
fs.writeFileSync('dist/schema.json', text);
fs.writeFileSync('native/src/schema.rs', `pub const ID: &str = "${hash}";\n`);
