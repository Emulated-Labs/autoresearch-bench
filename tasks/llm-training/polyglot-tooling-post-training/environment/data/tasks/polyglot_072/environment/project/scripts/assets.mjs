import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
mkdirSync('dist', {recursive:true});
const schema = JSON.parse(readFileSync('assets/schema.json','utf8'));
writeFileSync('dist/schema.json', JSON.stringify(schema) + '\n');
writeFileSync('dist/sieve.wasm', Buffer.from(readFileSync('assets/sieve.hex','utf8').trim(),'hex'));
