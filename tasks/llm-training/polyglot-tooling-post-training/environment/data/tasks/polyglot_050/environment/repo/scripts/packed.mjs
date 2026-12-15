import { mkdtempSync, cpSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
const root = resolve('.');
const temp = mkdtempSync(join(tmpdir(), 'folio-consumer-'));
const names = ['model', 'parser', 'theme-api', 'renderer', 'theme', 'indexer', 'preview'];
const dependencies = {};
for (const name of names) {
  const out = execFileSync('npm', ['pack', join(root, 'packages', name), '--pack-destination', temp, '--json'], {encoding: 'utf8'});
  dependencies[`@folio/${name}`] = `file:${join(temp, JSON.parse(out)[0].filename)}`;
}
writeFileSync(join(temp, 'package.json'), JSON.stringify({name:'consumer',private:true,type:'module',dependencies}));
execFileSync('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', '--offline'], {cwd:temp, stdio:'ignore'});
mkdirSync(join(temp, 'consumer'));
cpSync(join(root, 'consumer'), join(temp, 'consumer'), {recursive:true});
const which = process.argv[2] || 'theme-first';
execFileSync(process.execPath, [join(temp, 'consumer', `${which}.mjs`)], {stdio:'inherit'});
